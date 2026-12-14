# A matemática que o código implementa

Texto de estudo, não manual de um framework. O projecto existe para tornar
visíveis a regra da cadeia, o produto matricial e o contrato entre tensor,
camada e optimizador. A visita com os números que o código imprime está em
[como-funciona.ipynb](../como-funciona.ipynb), na raiz do repositório. Aqui
ficam as derivações. O código em `src/numgrad` é a mesma conta, escrita
para um array e não para um símbolo. Quando os dois discordam, a suíte
falha: ou contra uma conta fechada, ou contra o PyTorch, ou contra uma
diferença finita.

Notação: um Tensor guarda um array \(x\) e, se alguém lhe pedir o gradiente,
a derivada da perda escalar \(L\) em relação a esse array. Escreve-se
\(\partial L / \partial x\), com a mesma forma de \(x\).

## 1. O grafo é a regra da cadeia

Cada operação devolve um Tensor novo. Se algum dos pais pede gradiente, o
filho guarda esses pais e uma função local. A função local não conhece a
perda inteira. Conhece só a derivada da operação, aplicada ao gradiente que
já chegou de cima.

Se \(y = f(u)\) e \(u = g(x)\),

\[
\frac{\partial L}{\partial x}
  = \frac{\partial L}{\partial y} \frac{\partial y}{\partial u} \frac{\partial u}{\partial x}.
\]

`Tensor.backward` faz a regra da cadeia por esta ordem, que é a do código:

1. Se a perda é escalar e não veio gradiente, o gradiente de cima é \(1\).
2. Se o tensor não tem pais, é uma folha: soma esse gradiente ao que já
   tinha e acaba.
3. Visita os pais antes do filho e anota o filho no fim. A lista fica
   das folhas até à raiz. Um nó entra depois daquilo de que depende, não
   depois de quem depende dele.
4. Põe a vazio o gradiente dos nós do meio. As folhas não se tocam.
5. Escreve o gradiente de cima na raiz. Não acumula na raiz: esta chamada
   traz um gradiente novo.
6. Percorre a lista ao contrário, a raiz primeiro. A função local de \(y\)
   lê `y.grad`, já escrito por quem consome \(y\), e soma em cada pai o
   produto pela derivada local.

No fim, as folhas — os `Parameter` e qualquer Tensor criado com
`requires_grad=True` — têm \(\partial L / \partial \theta\).

Chamar `backward` outra vez no mesmo grafo acumula nas folhas. Os nós do
meio são recalculados, não somados a si próprios: se não se puser o
gradiente intermédio a zero no início da segunda passagem, a mensagem que
desce o grafo fica contaminada e a folha recebe o dobro do dobro. Há um
teste que fixa este ponto em \(x^2\): o gradiente é \(2x\), e a segunda
chamada leva-o a \(4x\), não a \(6x\).

Um resultado que não é escalar não tem um único gradiente. Tem um
Jacobiano. `backward()` sem argumento recusa-se, a não ser que o Tensor
seja escalar, caso em que o gradiente de cima é \(1\).

## 2. Broadcasting é a mesma variável repetida

Somar um array de forma \((3, 1)\) com um de forma \((1, 4)\) produz
\((3, 4)\). A entrada \(a_{i}\) foi usada em quatro somas. Se \(L\) depende
de todas,

\[
\frac{\partial L}{\partial a_i} = \sum_j \frac{\partial L}{\partial y_{ij}}.
\]

É a regra da cadeia para uma variável que aparece várias vezes, não uma
regra nova. `_unbroadcast` soma o gradiente nos eixos que tinham tamanho 1
no operando e tamanho maior no resultado, e soma também os eixos que o
broadcasting acrescentou à esquerda. Sem isto, o gradiente de um viés
`(10,)` num lote `(32, 10)` teria forma `(32, 10)` e o optimizador não
saberia o que somar a \(b\).

O mesmo acontece no produto elemento a elemento. Se \(y_{ij} = a_i b_j\),

\[
\frac{\partial L}{\partial a_i} = \sum_j \frac{\partial L}{\partial y_{ij}} b_j.
\]

## 3. Produto matricial

Para matrizes, \(Y = AB\) com \(A\) de forma \((n, k)\) e \(B\) de forma
\((k, m)\). A diferencial é \(dY = dA\, B + A\, dB\). O gradiente que desce,
\(G = \partial L / \partial Y\), contrai-se com isto:

\[
\frac{\partial L}{\partial A} = G B^{\mathsf T}, \qquad
\frac{\partial L}{\partial B} = A^{\mathsf T} G.
\]

Um vector é uma matriz a que se tirou uma dimensão: à esquerda entra como
linha, à direita como coluna, e essa dimensão é retirada do resultado. O
gradiente faz o caminho inverso e volta a espremer. Lotes são eixos à
esquerda das duas últimas dimensões. Se um dos lados não tinha esse eixo,
foi repetido, e o gradiente correspondente soma-se sobre o lote. É o mesmo
`_unbroadcast` da secção 2.

A camada densa usa esta regra com a convenção do PyTorch. O peso \(W\) tem
forma `(saídas, entradas)` e

\[
Y = X W^{\mathsf T} + b.
\]

O viés soma-se em broadcast sobre o lote, logo \(\partial L / \partial b\) é
\(G\) somado nas linhas do lote.

## 4. ReLU

\[
\operatorname{ReLU}(x) = \max(x, 0), \qquad
\frac{\partial}{\partial x}\operatorname{ReLU}(x) =
\begin{cases}
1 & x > 0 \\
0 & x \le 0.
\end{cases}
\]

Em zero a função não é diferenciável. O subgradiente é o intervalo \([0, 1]\).
Fica escolhido o valor 0, que é o que o PyTorch usa. Uma diferença finita
com o ponto exactamente em zero não é fiável: o passo \(\varepsilon\) cai
dum lado e do outro de um vértice. O gradient checking da ReLU usa
entradas afastadas de zero.

## 5. Log-softmax e entropia cruzada

O softmax de um vector de logits \(z\) é

\[
s_i = \frac{e^{z_i}}{\sum_k e^{z_k}}.
\]

Directamente, \(e^{1000}\) estoura. Subtrai-se o máximo, o que não muda
\(s\) porque \(e^{z_i - c} / \sum_k e^{z_k - c} = s_i\). O log-softmax estável é

\[
\log s_i = z_i - \max_k z_k - \log \sum_k \exp(z_k - \max_k z_k).
\]

A entropia cruzada de um exemplo com classe \(y\), em one-hot, é

\[
L = - \sum_i y_i \log s_i = - \log s_y.
\]

Num lote, a perda da biblioteca é a média, não a soma. Faltar o \(1/N\)
multiplica todos os gradientes por \(N\) e o teste contra a conta fechada
apanha-o.

A derivada, feita pelo caminho longo. Primeiro,

\[
\frac{\partial \log s_i}{\partial z_j} = \delta_{ij} - s_j.
\]

Depois, com \(y\) a somar 1,

\begin{align*}
\frac{\partial L}{\partial z_j}
  &= - \sum_i y_i (\delta_{ij} - s_j) \\
  &= - y_j + s_j \sum_i y_i \\
  &= s_j - y_j.
\end{align*}

Na média do lote divide-se por \(N\). O código não cola esta fórmula.
Multiplica o log-softmax pelo one-hot, soma, divide por \(N\) e muda o
sinal. A regra da cadeia do log-softmax, que é \(g - s \sum g\), produz
\(s - y\) sozinha. O teste de uma linha com logits \((1, 2, 3)\) e classe 2
compara o número com esta conta, e outro teste compara o lote com
`torch.nn.functional.cross_entropy`.

Duas consequências que convém ter visto uma vez:

- A soma das probabilidades é identicamente 1, logo o gradiente de
  \(\sum_i s_i\) é zero. Há um teste para isto.
- Num empate de logits enormes, \(s_i = 1/C\) e \(L = \log C\). A versão
  ingénua, `log(softmax(z))` sem subtrair o máximo, dá `nan`.

## 6. Inicialização de He

Uma camada linear com pesos independentes de média zero e variância
\(\sigma^2\), e entradas independentes de variância \(v\), produz uma
pré-activação de variância \(n_{\mathrm{in}} \sigma^2 v\). A ReLU põe a
zero metade dos valores, em média, e a variância da saída cai para cerca
de metade. Para a variância não murchar de camada em camada,

\[
\sigma = \sqrt{\frac{2}{n_{\mathrm{in}}}}.
\]

O viés começa a zero. O gerador é injectável para os testes poderem
repetir o mesmo sorteio; sem ele, cada `Linear` faz um sorteio novo.

## 7. SGD com momentum

A recorrência, com dampening 0, que é o valor por omissão, é a do PyTorch:

\begin{align*}
v_t &= \mu v_{t-1} + g_t, \\
\theta_t &= \theta_{t-1} - \alpha v_t.
\end{align*}

No primeiro passo não há \(v_0\): o buffer nasce igual a \(g_1\), não a
zero. Com Nesterov o passo usa \(g_t + \mu v_t\) em vez de \(v_t\).

`weight_decay` não é um segundo optimizador. Soma \(\lambda \theta\) ao
gradiente antes do momentum. É penalização L2. Não é AdamW, em que o
decaimento é subtraído do parâmetro fora do momento.

Dois passos com \(\theta = 1\), \(g = 0{,}5\), \(\alpha = 0{,}1\) e
\(\mu = 0{,}9\) dão \(\theta = 0{,}95\) e depois \(0{,}855\). O teste tem
estes números escritos, e outro teste percorre vários passos ao lado do
`torch.optim.SGD`, incluindo dampening, em que o primeiro passo não leva
o factor \((1 - \tau)\).

## 8. Adam e a correcção de viés

Com \(m_0 = v_0 = 0\),

\begin{align*}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2, \\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, \qquad
\hat v_t = \frac{v_t}{1-\beta_2^t}, \\
\theta_t &= \theta_{t-1} - \alpha \frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}.
\end{align*}

Se \(g_t\) fosse constante e igual a \(g\), a esperança de \(m_t\) seria
\(g (1-\beta_1^t)\), não \(g\). A divisão por \(1-\beta_1^t\) desfaz esse
factor. Sem ela, o primeiro passo é tímido demais: \(m_1 = (1-\beta_1) g\)
em vez de \(g\).

Com a correcção, no passo 1, \(\hat m_1 = g\) e \(\hat v_1 = g^2\), logo o
passo anda quase exactamente \(\alpha\) na direcção do sinal de \(g\),
desde que \(|g|\) seja muito maior que \(\varepsilon\). O teste põe
\(\theta = 1\), \(g = 0{,}5\), \(\alpha = 0{,}1\) e exige \(\theta = 0{,}9\).
No passo 2 a conta continua a fechar em \(0{,}8\). Um Adam sem correcção
de viés não acerta nenhum dos dois.

O `weight_decay` do Adam daqui é o do `torch.optim.Adam`: \(\lambda \theta\)
entra no gradiente antes dos momentos. AdamW fá-lo-ia fora. Não está
implementado, de propósito.

Cada parâmetro tem o seu contador de passos. Um parâmetro sem gradiente
num passo não avança o contador, como no PyTorch.

## 9. Diferenças finitas

Para uma coordenada,

\[
\frac{f(\theta + \varepsilon e_i) - f(\theta - \varepsilon e_i)}{2\varepsilon}
  = f'(\theta_i) + O(\varepsilon^2).
\]

A diferença central cancela o termo de ordem \(\varepsilon\). Com
\(\varepsilon = 10^{-5}\) e uma perda suave de escala 1, o erro de
truncagem fica muito abaixo de \(10^{-4}\). `gradcheck` compara esta
estimativa com o `backward` e falha se a distância passar de
\(\mathrm{atol} + \mathrm{rtol} \max(|a|, |n|)\).

Isto apanha uma derivada local que não corresponde à função que o forward
calculou. Não usa o PyTorch. O PyTorch apanha outra coisa: um gradiente
nosso que não é o da convenção que dissemos implementar (a transposta do
peso, o \(1/N\) da perda, o primeiro passo do momentum). Os dois oráculos
não se substituem.

A biblioteca trabalha em `float64`. Em `float32` a diferença finita perde
algarismos na subtracção de \(f(\theta+\varepsilon)\) e \(f(\theta-\varepsilon)\),
e a comparação com o PyTorch teria de alargar tolerâncias que escondem
erros reais.

## 10. O que isto não prova

Não prova que a rede generalize, excepto no holdout dos dígitos, e mesmo
aí só naquele corte e naquela semente. Não prova convolução, sequências,
nem que o mesmo grafo seria eficiente: cada operação é um kernel de NumPy
e o backward é Python. Não há GPU. Dropout, normalização de lote e AdamW
ficaram de fora porque não mudam o argumento — acrescentam fórmulas, não
uma ideia que ainda não esteja aqui.
