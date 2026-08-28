# Detecção de fraudes em transações financeiras

Projeto de Machine Learning desenvolvido para identificar se uma transação de cartão de crédito é legítima ou fraudulenta. O código compara três modelos de classificação, trata o forte desbalanceamento entre as classes e gera métricas e gráficos para avaliar os resultados.

## Estrutura do projeto

```text
Projeto DIO/
├── creditcard.csv
├── modelo_fraude_cartao.py
├── requirements.txt
├── README.md
└── resultados_fraude/
    ├── metricas.csv
    ├── melhores_parametros.json
    ├── comparacao_metricas.png
    ├── curvas_roc.png
    ├── curvas_precision_recall.png
    └── matrizes_confusao.png
```

## Dataset

O arquivo `creditcard.csv` contém transações financeiras representadas pelas seguintes colunas:

- `Time`: tempo decorrido entre as transações;
- `V1` a `V28`: variáveis numéricas transformadas para preservar a confidencialidade dos dados;
- `Amount`: valor da transação;
- `Class`: variável que o modelo deve prever, sendo `0` uma transação legítima e `1` uma fraude.

O conjunto é altamente desbalanceado: existem muito mais transações legítimas do que fraudulentas. Por isso, acurácia isolada não é uma boa métrica. Um modelo que classificasse tudo como legítimo teria acurácia alta, mas não encontraria nenhuma fraude.

## Tecnologias utilizadas

- Python;
- pandas e NumPy;
- scikit-learn;
- imbalanced-learn;
- Matplotlib e Seaborn.

## Instalação

Abra o terminal na pasta do projeto e instale as dependências:

```bash
pip install -r requirements.txt
```

## Como executar

Como o código e o dataset estão na mesma pasta, execute:

```bash
python modelo_fraude_cartao.py creditcard.csv
```

Por padrão, os resultados são gravados na pasta `resultados_fraude`.

### Escolha do oversampling

O método padrão é o `RandomOverSampler`:

```bash
python modelo_fraude_cartao.py creditcard.csv --oversampling random
```

Para usar SMOTE, que gera exemplos sintéticos da classe minoritária:

```bash
python modelo_fraude_cartao.py creditcard.csv --oversampling smote
```

Para treinar sem oversampling:

```bash
python modelo_fraude_cartao.py creditcard.csv --oversampling nenhum
```

Também é possível executar uma busca de hiperparâmetros para a Regressão Logística. Essa opção demora mais:

```bash
python modelo_fraude_cartao.py creditcard.csv --buscar-parametros
```

## Funcionamento do código

### 1. Carregamento e validação

A função `carregar_dados` lê o CSV com pandas, verifica se a coluna `Class` está presente e confirma que o problema possui duas classes. Depois, separa as variáveis de entrada (`X`) do alvo (`y`).

### 2. Divisão entre treino e teste

Os dados são divididos em 80% para treino e 20% para teste por meio de `train_test_split`. O parâmetro `stratify=y` mantém aproximadamente a mesma proporção de fraudes nos dois conjuntos. A semente `random_state=42` torna o experimento reproduzível.

O conjunto de teste não participa do treinamento. Ele é usado somente na avaliação final.

### 3. Preparação dos dados

Cada modelo é montado em um `Pipeline` do imbalanced-learn com as seguintes etapas:

1. `SimpleImputer`: preenche eventuais valores ausentes com a mediana da coluna;
2. `StandardScaler`: normaliza as variáveis para média próxima de zero e desvio-padrão próximo de um;
3. oversampling: aumenta somente a classe minoritária no conjunto de treino;
4. modelo: realiza o treinamento e gera as probabilidades de fraude.

O oversampling está dentro do pipeline. Isso é importante porque impede que amostras criadas a partir do treino apareçam no conjunto de teste ou nos folds de validação, evitando vazamento de dados.

### 4. Modelos avaliados

#### Regressão Logística

Apesar do nome “regressão”, é um algoritmo apropriado para classificação binária. Ele calcula a probabilidade de a transação pertencer à classe de fraude e funciona como um modelo linear de referência.

#### Random Forest

Combina várias árvores de decisão. Cada árvore aprende padrões ligeiramente diferentes e a decisão final é obtida pelo conjunto, o que permite representar relações não lineares.

#### Gradient Boosting

Utiliza árvores construídas sequencialmente. Cada nova árvore procura corrigir parte dos erros cometidos pelas anteriores. Foi implementado com `HistGradientBoostingClassifier`.

### 5. Geração das previsões

O método `predict_proba` gera a probabilidade de fraude. No teste atual, probabilidades maiores ou iguais a `0.5` são convertidas para a classe `1`; as demais são classificadas como `0`.

Esse limiar pode ser ajustado posteriormente. Um limiar menor tende a encontrar mais fraudes, mas também aumenta os falsos positivos. Um limiar maior costuma reduzir falsos positivos, mas pode deixar fraudes sem detecção.

## Métricas utilizadas

- **Precision:** entre as transações classificadas como fraude, indica a proporção que realmente era fraude;
- **Recall:** entre todas as fraudes existentes, indica quantas foram detectadas;
- **F1-score:** média harmônica entre precision e recall;
- **ROC-AUC:** mede a capacidade geral de separar as classes em diferentes limiares;
- **PR-AUC (Average Precision):** resume a relação entre precision e recall e costuma ser especialmente informativa em conjuntos muito desbalanceados;
- **Matriz de confusão:** apresenta acertos e erros de cada classe, incluindo fraudes detectadas e falsos positivos.

## Resultados obtidos

O conjunto de teste continha 98 transações fraudulentas.

| Modelo | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Fraudes detectadas | Falsos positivos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0,891304 | 0,836735 | 0,863158 | 0,966205 | 0,866226 | 82 de 98 | 10 |
| Random Forest | 0,743119 | 0,826531 | 0,782609 | 0,981639 | 0,840626 | 81 de 98 | 28 |
| Regressão Logística | 0,061308 | 0,918367 | 0,114943 | 0,972004 | 0,720353 | 90 de 98 | 1.378 |

### Interpretação

A Regressão Logística apresentou o maior recall: encontrou 90 das 98 fraudes. Entretanto, produziu 1.378 falsos positivos, o que explica a precision de apenas 6,13%. Em uma aplicação real, isso significaria muitos bloqueios ou alertas indevidos.

O Random Forest alcançou o maior ROC-AUC e apresentou um resultado muito superior ao da Regressão Logística no limiar de 0,5. Ele encontrou 81 fraudes e produziu 28 falsos positivos.

O Gradient Boosting apresentou o melhor equilíbrio prático. Ele encontrou 82 das 98 fraudes, gerou somente 10 falsos positivos e obteve os maiores valores de precision, F1-score e PR-AUC. Por isso, considerando o forte desbalanceamento do dataset, foi o melhor modelo deste experimento.

As métricas podem ser verificadas diretamente pelos resultados. No Gradient Boosting, por exemplo:

```text
Precision = 82 / (82 + 10) = 0,8913
Recall    = 82 / 98 = 0,8367
```

Um ROC-AUC alto não garante boa precision no limiar escolhido. Isso explica por que a Regressão Logística apresentou ROC-AUC de 0,9720 e, ao mesmo tempo, precision muito baixa. O ROC-AUC considera vários limiares; a precision exibida foi calculada especificamente com o limiar de 0,5.

## Gráficos gerados

- `comparacao_metricas.png`: comparação direta das métricas dos modelos;
- `curvas_roc.png`: relação entre a taxa de verdadeiros positivos e falsos positivos;
- `curvas_precision_recall.png`: relação entre precision e recall em diferentes limiares;
- `matrizes_confusao.png`: quantidade de acertos e erros de cada modelo.

Para este problema, a curva Precision-Recall merece atenção especial porque a fraude é uma classe rara.

## Possíveis melhorias

- ajustar o limiar de classificação conforme o custo de uma fraude não detectada e de um falso bloqueio;
- comparar o oversampling com modelos treinados usando `class_weight`;
- otimizar hiperparâmetros dos três modelos;
- utilizar validação cruzada estratificada para comparar a estabilidade dos resultados;
- testar outros algoritmos, como XGBoost ou LightGBM;
- salvar o melhor pipeline treinado com `joblib` para realizar previsões futuras;
- monitorar alterações no comportamento das transações depois da implantação.

## Conclusão

O projeto demonstra que métricas adequadas e tratamento do desbalanceamento são essenciais em detecção de fraude. Entre os modelos avaliados, o Gradient Boosting apresentou o resultado mais equilibrado, combinando boa detecção de fraudes com poucos falsos positivos.
