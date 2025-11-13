# labml_nn/capsule_networks.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class Squash(nn.Module):
    '''
    Função de squashing do artigo dada pela equação 1
    v_j = (||s_j||²/(1+||s_j||²))(s_j/||s_j||)

    s_j/||s_j|| -> normaliza o comprimento the todas as capsulas
    ||s_j||²/(1+||s_j||²) -> encolhe as capsulas que tem comprimento<1
    '''
    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        '''
        O formato de s é `[batch_size, n_capsules, n_features]`
        '''
        s2 = (s ** 2).sum(dim=-1, keepdim=True) # ||s_j||²
        return (s2 / (1.0 + s2)) * (s / torch.sqrt(s2 + self.epsilon)) # Adicionamos epsilon quando calculamos ||s_j|| para ter certeza que ele não se torna zero. Caso se torne zero, começara a entregar `nan` e o treinamento irá falhar.


class Router(nn.Module):
    '''
    Este é o mecanismo de routing descrito no artigo.
    Você pode usar várias camadas de roteamento em seus modelos.
    Isso combina o cálculo de s_j para esta camada e o algoritmo de routing descrito no procedimento 1
    '''
    def __init__(self, in_caps: int, out_caps: int, in_d: int, out_d: int, iterations: int = 3):
        '''
        `in_caps` representa o número de cápsulas e `in_d` o número de características por cápsulas da camada inferior. `out_caps` e `out_d` são iguais para esta camada.

        `iterations` representa o número de iterações de roteamento, simbolizado por `r` no artigo.
        '''
        super().__init__()
        self.in_caps = in_caps
        self.out_caps = out_caps
        self.in_d = in_d
        self.out_d = out_d
        self.iterations = iterations
        self.softmax = nn.Softmax(dim=2)
        self.squash = Squash()

        self.weight = nn.Parameter(torch.randn(in_caps, out_caps, in_d, out_d) * 0.1) # Esta é a matriz de pesos w_ij . Ela mapeia cada cápsula na camada inferior para cada cápsula nesta camada.

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        '''
        O formato de u é [batch_size, n_capsules, n_features]. Estas sao as cápsulas da camada inferior
        '''

        u_hat = torch.einsum('ijnm,bin->bijm', self.weight, u) # Aqui, j é usado para indexar as cápsulas nesta camada, enquanto i é usado para indexar as cápsulas na camada abaixo (anterior).
        # û_i|j = w_ij u_i

        b = u.new_zeros(u.shape[0], self.in_caps, self.out_caps)
        v = None
        # Os logits iniciais b_ij são as probabilidades a priori logarítimicas de que a cápsula i deva estar acoplada à cápsula j. Inicializamos esses logits em zero.


        for _ in range(self.iterations):
            '''
            iterate
            '''
            c = self.softmax(b) # routing softmax c_ij = exp(b_ij)/(sum_k exp(b_ik))

            s = torch.einsum('bij,bijm->bjm', c, u_hat) # s_j = sum_i c_ij û_j|i

            v = self.squash(s) # v_j = squash(s_j)

            a = torch.einsum('bjm,bijm->bij', v, u_hat) # a_ij == v_j cdot û_j|i

            b = b + a # b_ij <- b_ij + v_j cdot û_j|i
        return v


class MarginLoss(nn.Module):
    '''
    MarginLoss para existência de classes

    Uma perda de margem separada é usada para cada cápsula
    de saída e a perda total é a soma delas. O comprimento de cada cápsula
    de saída é a probabilidade de a classe estar presente na entrada.

    A perda para cada cápsula de saída ou classe k é:

    L_k = T_k max(0, M⁺ - ||v_k||)² + lambda(1-T_k) max(0, ||v_k|| - m⁻)²

    T_k é 1 se a classe k estiver presente e 0 caso contrário. O primeiro
    componente da perda é 0 quando a classe não está presente e o segundo componente é 0 se a classe estiver presente. O max(0, x) é usado para evitar previsões que vão a extremos. m⁺ é definido como 0,9 e m⁻ como 0,1 no artigo.

    A ponderação lambda é usada para impedir que o comprimento de todas as cápsulas diminua durante a fase inicial de treinamento
    '''
    def __init__(self, *, n_labels: int, lambda_: float = 0.5, m_positive: float = 0.9, m_negative: float = 0.1, eps: float = 1e-8):
        super().__init__()
        self.m_negative = m_negative
        self.m_positive = m_positive
        self.lambda_ = lambda_
        self.n_labels = n_labels
        self.eps = eps

    def forward(self, v: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        '''
        v e v_j são as cápsulas de saída compactadas.
        Elas têm o formato [batch_size, n_labels, n_features]; ou seja, há uma
        cápsula para cada rótulo

        Labels são os rótulos e têm o formato [batch_size]
        '''
        v_norm = torch.sqrt((v ** 2).sum(dim=-1) + self.eps) # ||v_j||

        labels_onehot = torch.eye(self.n_labels, device=labels.device)[labels]
        # Labels é um conjunto de rótulos codificados em one-hot com formato [batch_size, n_labels]

        loss_pos = labels_onehot * F.relu(self.m_positive - v_norm) ** 2
        loss_neg = (1.0 - labels_onehot) * F.relu(v_norm - self.m_negative) ** 2

        loss = loss_pos + self.lambda_ * loss_neg

        return loss.sum(dim=-1).mean()
