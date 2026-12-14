# numgrad

Projecto de estudo. Não substitui o PyTorch e não é um modelo para pôr
em produção. Foi escrito para abrir, devagar, conceitos que um framework
executa sem mostrar:

1. **Cálculo multivariável.** A regra da cadeia num grafo. O gradiente com
   a mesma forma do parâmetro. A soma quando a mesma variável entra em
   várias contas, que é o que o broadcasting esconde. A derivada de
   softmax com entropia cruzada, feita pelo caminho longo e não colada.
2. **Álgebra linear.** O produto matricial e as duas transpostas do
   gradiente. A camada densa \(Y = X W^{\mathsf T} + b\). A inicialização
   de He como controlo de variância através da ReLU.
3. **Objectos com um trabalho só.** `Tensor` guarda o valor e a aresta do
   grafo. `Parameter` é a folha em que o optimizador pode mexer. `Module`
   junta parâmetros e define `forward`. O optimizador não constrói grafo:
   lê `.grad` e escreve `.data`.
4. **Como é que o estudo não vira decorar.** Cada fórmula tem uma conta
   fechada, o mesmo número no PyTorch em `float64`, ou uma diferença
   finita. Os três não se substituem.

Começa por [como-funciona.ipynb](como-funciona.ipynb). Cada secção diz a
conta e, na célula a seguir, o número que o código imprime. As derivações
sem esse passeio estão em [docs/matematica.md](docs/matematica.md).

O núcleo é NumPy, em `float64`, e não importa PyTorch nem TensorFlow. O
PyTorch entra só nos testes, como oráculo.

## O que está aqui

- `Tensor` com soma, produto, divisão, potência, exponencial, logaritmo,
  redução, transposta, reshape, ReLU, softmax e log-softmax estável.
- `Linear`, `ReLU`, `Softmax`, `Sequential` e entropia cruzada média.
- SGD com momentum (e Nesterov) e Adam com correcção de viés, na mesma
  recorrência que o PyTorch.
- Gradient checking por diferenças finitas centrais.
- Três bases: XOR, meias-luas e dígitos 8×8.

Ficou de fora, de propósito: convolução, GPU, dropout, normalização de
lote e AdamW. Nenhuma destas fórmulas muda o argumento. O texto está em
[docs/matematica.md](docs/matematica.md).

Tudo é `float64`. Em `float32` a diferença finita perde algarismos e as
tolerâncias teriam de ser tão largas que deixavam passar um gradiente errado.

## Instalação

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[test]"   # Windows
# .venv/bin/python -m pip install -e ".[test]"     # Linux ou macOS
```

O núcleo pede só o NumPy. O extra `test` instala o pytest e o PyTorch,
usado exclusivamente pela suíte.

## O laço

```python
import numpy as np
from numgrad import Adam, Linear, ReLU, Sequential, Tensor, cross_entropy

x = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([0, 1, 1, 0])
net = Sequential(
    Linear(2, 16, rng=np.random.default_rng(0)),
    ReLU(),
    Linear(16, 2, rng=np.random.default_rng(1)),
)
opt = Adam(net.parameters(), lr=0.1)
for _ in range(400):
    opt.zero_grad()
    loss = cross_entropy(net(x), y)
    loss.backward()
    opt.step()
```

`Linear` guarda `Parameter`. `cross_entropy` constrói o grafo. `backward`
enche `.grad`. `Adam.step` escreve em `.data`. O mesmo laço, com esta
semente, chega a perda 0.000447 e à previsão `[0, 1, 1, 0]`.

## Três bases

Não são um ranking. São exercícios de estudo: cada uma deixa de bater
certo se um conceito específico estiver errado. Os números são de uma
corrida com semente fixa; os scripts repetem-na.

| Base | O que tem de acontecer | Resultado |
| --- | --- | --- |
| XOR, 4 pontos | uma rede linear não separa; a ReLU tem de dobrar a fronteira | 100% em 400 passos, perda 0.000447 |
| Meias-luas, 200 pontos | a fronteira é curva; a acurácia é no conjunto gerado, não num holdout | 100%, perda 0.000258 |
| Dígitos 8×8, 10 classes | softmax a sério, com 360 imagens de teste que o treino não viu | treino 99.9% (1437), teste 98.6% (360) |

```bash
python examples/train_xor.py
python examples/train_moons.py
python examples/train_digits.py
```

Os dígitos são o conjunto de E. Alpaydin e C. Kaynak (UCI, 1998) na
versão 8×8 distribuída com o scikit-learn. Pixels de 0 a 16, divididos
por 16 no carregador. A fonte está em `src/numgrad/data/__init__.py`.

XOR e luas confirmam que o grafo aprende. Só o holdout dos dígitos fala
de generalização, e só naquele corte (80/20, semente 0) e naquela rede
64–64–10, 25 épocas, Adam com lr 0.01 e lotes de 64.

## Como é que um gradiente é dado como certo

Há três oráculos, e não se substituem.

1. Contas fechadas. Soma com broadcast, \(x^2\), ReLU, log-softmax de um
   empate, entropia cruzada de uma linha, dois passos de SGD, dois passos
   de Adam. Os números estão escritos no teste, não calculados pela
   biblioteca.
2. O PyTorch, em `float64`, nas mesmas formas: produto matricial com lote
   e vectores, a rede inteira (valores e gradientes dos pesos, do viés e
   da entrada), SGD e Adam durante vários passos.
3. `gradcheck`: diferença central \((f(\theta+\varepsilon)-f(\theta-\varepsilon))/2\varepsilon\)
   contra o `backward`, numa rede com ReLU afastada do vértice. Há também
   um teste em que o gradiente analítico é cortado a metade e o
   `gradcheck` tem de falhar.

```bash
python -m pytest -q
```

## Mapa

| Ficheiro | Responsabilidade |
| --- | --- |
| `src/numgrad/tensor.py` | o grafo e as derivadas locais |
| `src/numgrad/nn.py` | `Module`, camadas, entropia cruzada |
| `src/numgrad/optim.py` | SGD e Adam, fora do grafo: lêem `.grad`, escrevem `.data` |
| `src/numgrad/gradcheck.py` | diferenças finitas |
| `src/numgrad/datasets.py` | XOR, luas e dígitos |
| `docs/matematica.md` | as derivações |

`Module` é o contrato: `__call__` delega em `forward`, `parameters` junta
os `Parameter` por ordem de construção. `Sequential` é uma lista de
módulos. O optimizador não é um módulo e não constrói grafo.

## Licença

MIT. Ver [LICENSE](LICENSE).
