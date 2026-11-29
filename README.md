# Heart-Murmur-Classification
Assignment for the Machine Learning II Class, 3ºYear, 1ºSemester, Bachelor in Bioinformatics.
---

Trabalho de classificação de sopro cardíaco por paciente, usando a parte pública do CirCor DigiScope, com CNN 2D e RNN LSTM/BiLSTM. A escolha do modelo é feita por **Weighted Accuracy (WA) na validação**; o conjunto de teste é usado apenas para avaliação.

## Ficheiros

- `Heart_Murmur_Classification.ipynb`: exploração, pré-processamento, experiências, avaliação e célula independente para o bónus na secção 11.
- `utils.py`: funções de preparação dos sinais, treino, métricas, agregação e inferência sem rótulos.
- `requirements.txt`: bibliotecas Python necessárias (sem versões fixas, que devem ser recolhidas do ambiente original).

## Organização das pastas

Executar Jupyter a partir da pasta que contém o notebook e `utils.py`.

```text
projeto/
├── Heart_Murmur_Classification.ipynb
├── utils.py
├── requirements.txt
├── dataset/
│   ├── training_data.csv
│   ├── training_data/
│   │   ├── <patient_id>_<local>.wav
│   │   └── ...
│   └── hidden_data/             # quando os WAV ocultos forem fornecidos
│       └── <patient_id>_<local>.wav
└── results/                     # gerada pelo notebook
    ├── logmel_normalizer.npz
    ├── cnn/
    │   └── cnn_com_pesos.keras
    └── comparacao_final/
        └── modelo_escolhido_validacao.json
```

O conjunto público esperado tem **942 pacientes e 3163 gravações WAV**. Os áudios **não** devem ser incluídos na submissão de código (instrução do enunciado).

## Como instalar e executar

1. Criar e ativar um ambiente Python com a mesma versão usada no trabalho (o notebook regista Python 3.11.18).
2. Instalar dependências: `python -m pip install -r requirements.txt`.
3. Colocar o dataset público na estrutura acima.
4. Abrir o notebook com `jupyter notebook` ou `jupyter lab` e executar as secções por ordem.
5. Os checkpoints, normalização, splits, CSV de previsões e relatórios são escritos em `results/`.

**Nota de reprodutibilidade:** a lista de dependências não foi fixada às versões do ambiente de treino, porque estas não constam dos materiais fornecidos. Registar as versões reais com `python -m pip freeze > requirements-lock.txt` **no ambiente original** antes da entrega, se possível. Não confundir as versões da máquina em que este pacote foi preparado com as versões usadas nos treinos.

## Seleção, avaliação e resultados

- Divisão por paciente: 70% treino, 15% validação, 15% teste.
- Janelas: 4 s; avanço: 2 s; 4000 Hz; log-mel: 64 × 122.
- Estatísticas de normalização: ajustadas apenas no treino.
- Predição por paciente: média das probabilidades por janela dentro da gravação, depois média das gravações do paciente, seguida de `argmax`.
- Métrica principal: WA por paciente com pesos 5 (Present), 3 (Unknown), 1 (Absent).
- Modelo selecionado: CNN 2 com pesos de classe; WA validação 72,96% e WA teste interno 75,93% nos outputs guardados do notebook.

O notebook guarda a decisão em `results/comparacao_final/modelo_escolhido_validacao.json`. O melhor checkpoint e o normalizador permitem aplicar a CNN a novos pacientes **sem repetir o treino**.

## CSV da competição (bónus)

Quando forem distribuídos os ficheiros ocultos:

1. Colocar os WAV em `dataset/hidden_data/` (ou alterar a pasta indicada na secção 11 do notebook).
2. Confirmar que seguem a convenção `<patient_id>_<local>.wav`. Caso contrário, adaptar a leitura dos identificadores.
3. Confirmar que existem `results/logmel_normalizer.npz`, `results/comparacao_final/modelo_escolhido_validacao.json` e o checkpoint `.keras` escolhido.
4. Executar **apenas a última célula** do notebook (secção 11) num kernel com TensorFlow disponível. Ela não precisa de treinar as redes.
5. Verificar o ficheiro `submissao_bonus.csv`: cabeçalho literal `patient_id,murmur`, uma linha por paciente oculto, rótulos apenas Present/Unknown/Absent.

**Importante:** não existe um CSV real da competição neste pacote, porque os WAV ocultos e os checkpoints não foram fornecidos. A célula não inventa previsões.

## Materiais da entrega

Segundo o enunciado, entregar no Moodle:

- Código executável e instruções (este notebook + `utils.py` + README; não incluir o dataset).
- Apresentação final em **PDF** para **10 minutos**, com arquiteturas, estratégias, resultados e discussão.
- CSV real de previsões no conjunto oculto (formato acima).
- Formulário oficial de autoavaliação com contribuição de cada um dos três elementos.

**Prazo:** 30 de novembro de 2026, 23:59. As apresentações decorrem em 3 e 10 de dezembro de 2026. Os três elementos devem saber explicar as decisões e a implementação.

