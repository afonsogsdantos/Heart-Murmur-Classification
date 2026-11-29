from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

CLASSES = ("Present", "Unknown", "Absent")


def plot_class_distribution(patients):
    """Distribuição de rótulos, contando cada paciente uma única vez."""
    counts = patients["murmur"].value_counts().reindex(CLASSES, fill_value=0)
    proportions = 100 * counts / len(patients)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(counts.index, counts.to_numpy())
    for bar, count, proportion in zip(bars, counts, proportions):
        ax.annotate(
            f"{count} ({proportion:.1f}%)",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5), textcoords="offset points", ha="center",
        )
    ax.set(
        xlabel="Classificação do sopro",
        ylabel="Número de pacientes",
        title="Distribuição das classes",
    )
    ax.set_ylim(0, max(counts.max() * 1.2, 1))
    fig.tight_layout()
    plt.show()


def audio_headers(paths):
    """Lê metadados WAV sem carregar os sinais completos."""
    rows = []
    for path in paths:
        path = Path(path)
        info = sf.info(str(path))
        rows.append({
            "filename": path.name,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "duration_s": info.duration,
        })
    return pd.DataFrame(rows, columns=["filename", "sample_rate", "channels", "duration_s"])


def plot_duration_distribution(audio_stats):
    """Histograma descritivo das durações das gravações fornecidas."""
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    ax.hist(audio_stats["duration_s"], bins=30, edgecolor="white")
    ax.set(xlabel="Duração (s)", ylabel="Gravações",
           title="Duração das gravações")
    fig.tight_layout()
    plt.show()


def plot_recording_coverage(recordings):
    per_patient = recordings.groupby("patient_id").size()

    locations = (
        recordings["location"]
        .str.split("_").str[0]
        .value_counts()
        .sort_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))

    per_patient.value_counts().sort_index().plot.bar(
        ax=axes[0], rot=0
    )
    axes[0].set(
        xlabel="Gravações por paciente",
        ylabel="Número de pacientes",
        title="Distribuição de gravações por paciente"
    )

    locations.plot.bar(ax=axes[1], rot=0)
    axes[1].set(
        xlabel="Localização de auscultação",
        ylabel="Número de gravações",
        title="Distribuição por localização"
    )

    fig.tight_layout()
    plt.show()


def build_window_manifest(recordings, window_seconds=4.0, stride_seconds=2.0, sample_rate=4000):
    """Indexa janelas com sobreposição, sem carregar todos os áudios para memória.

    A janela final é alinhada com o fim da gravação, para não descartar o áudio final.
    Ficheiros mais curtos do que uma janela serão preenchidos com zeros ao serem lidos.
    """
    if window_seconds <= 0 or not (0 < stride_seconds <= window_seconds):
        raise ValueError('A duração e o avanço das janelas devem ser positivos; avanço <= duração.')
    target_frames = int(round(window_seconds * sample_rate))
    stride_frames = int(round(stride_seconds * sample_rate))
    if target_frames < 1 or stride_frames < 1:
        raise ValueError('A janela ou o avanço têm menos de uma amostra.')
    required = {'path', 'filename', 'patient_id', 'location'}
    if not required.issubset(recordings.columns):
        raise ValueError(f'Colunas em falta: {sorted(required - set(recordings.columns))}')

    rows = []
    for rec in recordings.itertuples(index=False):
        wav_path = Path(rec.path)
        info = sf.info(str(wav_path))
        if info.samplerate != sample_rate:
            raise ValueError(f'{wav_path.name}: esperados {sample_rate} Hz, obtidos {info.samplerate} Hz.')
        if info.frames <= 0:
            raise ValueError(f'{wav_path.name}: áudio vazio.')
        total = info.frames
        if total <= target_frames:
            starts = [0]
        else:
            starts = list(range(0, total - target_frames + 1, stride_frames))
            final_start = total - target_frames
            if starts[-1] != final_start:
                starts.append(final_start)
        for index, start in enumerate(starts):
            stop = min(start + target_frames, total)
            rows.append({
                'path': wav_path,
                'filename': rec.filename,
                'patient_id': str(rec.patient_id),
                'location': rec.location,
                'murmur': getattr(rec, 'murmur', None),
                'window_index': index,
                'start_sample': start,
                'stop_sample': stop,
                'total_samples': total,
                'sample_rate': sample_rate,
                'pad_samples': target_frames - (stop - start),
                'start_s': start / sample_rate,
                'stop_s': stop / sample_rate,
            })
    return pd.DataFrame(rows)


def extract_logmel_window(window, *, window_seconds=4.0, sample_rate=4000,
                          n_fft=512, hop_length=128, n_mels=64,
                          fmin=20, fmax=1500):
    """Extrai um log-mel de uma janela indexada, sem usar estatísticas de outros dados.

    A referência dos dB é fixa (1.0), não o máximo de cada janela. A normalização
    estatística deverá ser ajustada apenas aos pacientes de treino de cada experiência.
    """
    if not (0 <= fmin < fmax <= sample_rate / 2):
        raise ValueError('Intervalo de frequências incompatível com a taxa de amostragem.')
    if n_fft <= 0 or hop_length <= 0 or n_mels <= 0:
        raise ValueError('Parâmetros espectrais inválidos.')
    expected_frames = int(round(window_seconds * sample_rate))
    start, stop = int(window['start_sample']), int(window['stop_sample'])
    if start < 0 or stop <= start:
        raise ValueError('Intervalo de leitura inválido.')
    with sf.SoundFile(str(window['path'])) as handle:
        if handle.samplerate != sample_rate:
            raise ValueError(f'Frequência de amostragem diferente de {sample_rate} Hz.')
        if stop > handle.frames:
            raise ValueError('Janela ultrapassa o comprimento real da gravação.')
        handle.seek(start)
        audio = handle.read(frames=stop - start, dtype='float32', always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError('Áudio vazio ou com amostras inválidas.')
    audio = audio.mean(axis=1)  # Mantém o processamento seguro para gravações multicanal.
    audio = audio - audio.mean()  # Remoção do componente contínuo (DC), por janela.
    if len(audio) > expected_frames:
        raise ValueError('Janela maior do que a duração definida.')
    audio = np.pad(audio, (0, expected_frames - len(audio)), mode='constant')

    mel = librosa.feature.melspectrogram(
        y=audio.astype('float32'), sr=sample_rate,
        n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
        fmin=fmin, fmax=fmax, power=2.0, center=False,
    )
    features = librosa.power_to_db(mel, ref=1.0, top_db=None).astype('float32')
    if not np.isfinite(features).all():
        raise ValueError('Log-mel com valores inválidos.')
    return features


def plot_logmel_window(logmel, *, sample_rate=4000, hop_length=128, fmin=20, fmax=1500):
    """Ilustração de uma janela transformada, diferente da exploração de áudios inteiros."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = librosa.display.specshow(logmel, sr=sample_rate, hop_length=hop_length,
                                  x_axis='time', y_axis='mel', fmin=fmin, fmax=fmax,
                                  ax=ax)
    ax.set(title='Log-mel-espectrograma de uma janela de treino',
           xlabel='Tempo (s)', ylabel='Frequência (Hz)')
    fig.colorbar(im, ax=ax, label='Energia (dB; referência fixa)')
    fig.tight_layout()
    plt.show()


def fit_logmel_normalizer(train_windows, feature_kwargs=None, progress_every=0):
    """Calcula médias e desvios-padrão por banda mel, APENAS nas janelas de treino.

    Usa somas acumuladas para não manter todos os espectrogramas em memória.
    O progresso pode ser apresentado de progress_every em progress_every janelas.
    """
    if train_windows.empty:
        raise ValueError('Não há janelas de treino.')
    options = feature_kwargs or {}
    total = total_sq = None
    num_frames = 0
    for index, (_, row) in enumerate(train_windows.iterrows(), start=1):
        features = extract_logmel_window(row, **options).astype('float64')
        if total is None:
            total = np.zeros(features.shape[0], dtype='float64')
            total_sq = np.zeros(features.shape[0], dtype='float64')
        total += features.sum(axis=1)
        total_sq += np.square(features).sum(axis=1)
        num_frames += features.shape[1]
        if progress_every and index % progress_every == 0:
            print(f'Normalização: {index}/{len(train_windows)} janelas analisadas')
    mean = total / num_frames
    variance = np.maximum(total_sq / num_frames - mean**2, 1e-12)
    std = np.sqrt(variance)
    return mean.astype('float32'), std.astype('float32')


def normalize_logmel(logmel, mean, std):
    """Aplica estatísticas calculadas apenas no treino às restantes janelas."""
    features = np.asarray(logmel, dtype='float32')
    m = np.asarray(mean, dtype='float32').reshape(-1, 1)
    s = np.asarray(std, dtype='float32').reshape(-1, 1)
    if features.ndim != 2 or m.shape[0] != features.shape[0] or s.shape[0] != features.shape[0]:
        raise ValueError('A normalização deve ter uma estatística por banda mel.')
    if not (np.isfinite(features).all() and np.isfinite(m).all() and np.isfinite(s).all()):
        raise ValueError('A normalização recebeu valores não finitos.')
    if (s <= 0).any():
        raise ValueError('O desvio-padrão deve ser positivo em todas as bandas.')
    return ((features - m) / np.maximum(s, 1e-6)).astype('float32')


def format_model_inputs(logmel):
    """Organiza o mesmo espectrograma para a CNN 2D e para a LSTM."""
    x = np.asarray(logmel, dtype='float32')
    if x.ndim != 2:
        raise ValueError('O log-mel deve ter dimensão (frequências, tempo).')
    return x[..., np.newaxis], x.T.copy()


def prepare_window_inputs(window, mean, std, feature_kwargs=None):
    """Prepara uma janela para ambas as redes, com a normalização ajustada no treino.

    A mesma função deve ser utilizada nos conjuntos de treino, validação e teste.
    Não guarda as janelas processadas em memória.
    """
    features = extract_logmel_window(window, **(feature_kwargs or {}))
    normalized = normalize_logmel(features, mean, std)
    return format_model_inputs(normalized)



# ------------------------------------------------------------
# Visualizações utilizadas no notebook; não alteram os sinais nem
# as características fornecidas aos modelos.
# ------------------------------------------------------------

def plot_duration_by_class(audio_stats):
    """Compara a duração dos ficheiros WAV por rótulo do paciente."""
    required = {'murmur', 'duration_s'}
    if not required.issubset(audio_stats.columns):
        raise ValueError(f'Colunas em falta: {sorted(required - set(audio_stats.columns))}')
    durations = [
        audio_stats.loc[audio_stats['murmur'] == label, 'duration_s'].dropna().to_numpy()
        for label in CLASSES
    ]
    if any(len(v) == 0 for v in durations):
        raise ValueError('Pelo menos uma classe não contém durações válidas.')

    fig, ax = plt.subplots(figsize=(9, 3.7))
    ax.boxplot(durations, tick_labels=CLASSES, vert=False,
               patch_artist=True, showfliers=False)
    ax.set(xlabel='Duração de cada gravação (s)',
           ylabel='Diagnóstico do paciente',
           title='Distribuição da duração das gravações por classe')
    ax.grid(axis='x', alpha=0.22)
    fig.tight_layout()
    plt.show()


def plot_window_segmentation(recording_windows, *, sample_rate=4000, max_windows=4):
    """Ilustra as primeiras janelas e a forma de onda de um único áudio de treino."""
    if recording_windows.empty:
        raise ValueError('É necessário fornecer janelas de uma gravação.')
    if recording_windows['filename'].nunique() != 1:
        raise ValueError('As janelas mostradas devem pertencer à mesma gravação.')
    if max_windows < 1:
        raise ValueError('max_windows deve ser positivo.')

    windows = recording_windows.sort_values('window_index').head(max_windows)
    path = Path(windows.iloc[0]['path'])
    last_visible = float(windows['stop_s'].max())
    with sf.SoundFile(str(path)) as source:
        if source.samplerate != sample_rate:
            raise ValueError('Frequência de amostragem inesperada.')
        n_frames = min(source.frames, int(np.ceil(last_visible * sample_rate)))
        audio = source.read(frames=n_frames, dtype='float32', always_2d=True).mean(axis=1)
    time_s = np.arange(len(audio)) / sample_rate

    fig, (ax_wave, ax_windows) = plt.subplots(
        2, 1, figsize=(11, 5), sharex=True,
        gridspec_kw={'height_ratios': [2.3, 1.5]},
    )
    ax_wave.plot(time_s, audio, linewidth=0.55)
    ax_wave.set(ylabel='Amplitude',
                title=f'Segmentação temporal — {path.name} (exemplo de treino)')
    ax_wave.grid(axis='x', alpha=0.18)

    for position, row in enumerate(windows.itertuples(index=False)):
        start = float(row.start_s)
        duration = float(row.stop_s) - start
        color = f'C{position % 10}'
        ax_windows.broken_barh([(start, duration)],
                               (position - 0.35, 0.7), facecolors=color, alpha=0.75)
        ax_windows.text(start + duration/2, position,
                        f'Janela {int(row.window_index) + 1}',
                        va='center', ha='center', color='white', weight='bold', fontsize=9)
    ax_windows.set_yticks(range(len(windows)))
    ax_windows.set_yticklabels([f'{int(x) + 1}' for x in windows['window_index']])
    ax_windows.set(ylabel='Índice da janela', xlabel='Tempo (s)')
    ax_windows.set_xlim(0, max(last_visible, 0.001))
    ax_windows.set_ylim(-0.6, len(windows) - 0.4)
    ax_windows.invert_yaxis()
    fig.tight_layout()
    plt.show()


def plot_logmel_normalization_comparison(raw_logmel, normalized_logmel, *,
                                         sample_rate=4000, hop_length=128,
                                         fmin=20, fmax=1500):
    """Compara a mesma janela em dB e após normalização por banda mel."""
    raw = np.asarray(raw_logmel)
    normalized = np.asarray(normalized_logmel)
    if raw.ndim != 2 or raw.shape != normalized.shape:
        raise ValueError('As matrizes devem ter a mesma forma (bandas, instantes).')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    images = []
    for ax, values, title in zip(
        axes, (raw, normalized),
        ('Antes da normalização — energia em dB',
         'Depois da normalização — z-score por banda'),
    ):
        images.append(librosa.display.specshow(
            values, sr=sample_rate, hop_length=hop_length,
            x_axis='time', y_axis='mel', fmin=fmin, fmax=fmax, ax=ax,
        ))
        ax.set(title=title, xlabel='Tempo (s)', ylabel='Frequência (Hz)')
    fig.colorbar(images[0], ax=axes[0], label='Energia (dB)', shrink=0.85)
    fig.colorbar(images[1], ax=axes[1], label='Valor padronizado (z-score)', shrink=0.85)
    fig.suptitle('A mesma janela antes e depois da normalização')
    plt.show()


# ============================================================================
# Treino e avaliação da CNN (secção 6 do notebook)
# As funções de extração e normalização das secções anteriores não são alteradas.
# ============================================================================


def compute_training_class_weights(train_labels, exponent=0.5):
    """Pesos para a loss das JANELAS de treino, derivados apenas do treino.

    w_c = (N / (K * n_c)) ** exponent; normalização E_treino[w_y] = 1.
    exponent=0 ignora o desbalanceamento; exponent=1 dá o balanceamento
    inverso clássico; 0.5 atenua os pesos extremos de classes pequenas.
    Não confundir com os pesos clínicos 5/3/1 da avaliação por paciente.
    """
    labels = np.asarray(train_labels, dtype=int)
    n_classes = len(CLASSES)
    if labels.ndim != 1 or labels.size == 0 or np.any((labels < 0) | (labels >= n_classes)):
        raise ValueError('Rótulos de treino inválidos.')
    if not 0 <= exponent <= 1:
        raise ValueError('exponent deve pertencer a [0, 1].')
    counts = np.bincount(labels, minlength=n_classes).astype('int64')
    if (counts == 0).any():
        raise ValueError('Todas as classes devem estar presentes no treino.')
    unscaled = (len(labels) / (n_classes * counts)) ** exponent
    weights = unscaled / np.average(unscaled, weights=counts)
    result = {i: float(weights[i]) for i in range(n_classes)}
    summary = pd.DataFrame({
        'Classe': CLASSES,
        'Janelas de treino': counts,
        'Proporção (%)': np.round(100 * counts / counts.sum(), 2),
        'Peso da loss': np.round(weights, 4),
    })
    return result, summary


def _cnn_cache_fingerprint(windows, mean, std, feature_kwargs):
    """Identifica a configuração, partição, ordem e ficheiros de origem da cache."""
    import hashlib
    import json
    h = hashlib.sha256()
    h.update(json.dumps(feature_kwargs, sort_keys=True).encode('utf8'))
    h.update(np.asarray(mean, dtype='float32').tobytes())
    h.update(np.asarray(std, dtype='float32').tobytes())
    required = {'path', 'start_sample', 'stop_sample'}
    if not required.issubset(windows.columns):
        raise ValueError(f'Faltam colunas da janela: {required - set(windows.columns)}')
    for path, start, stop in windows[['path', 'start_sample', 'stop_sample']].itertuples(index=False, name=None):
        h.update(f'{Path(path).resolve()}|{int(start)}|{int(stop)}\n'.encode('utf8'))
    for filename in sorted({str(Path(p).resolve()) for p in windows['path']}):
        info = Path(filename).stat()
        h.update(f'{filename}|{info.st_size}|{info.st_mtime_ns}\n'.encode('utf8'))
    return h.hexdigest()


def cache_cnn_logmels(windows, mean, std, feature_kwargs, cache_path,
                      progress_every=2500):
    """Pré-calcula log-mel normalizado uma única vez, sem carregar tudo para RAM.

    Grava uma matriz .npy (N, mel, tempo) float32, com acesso por mmap.
    Reutiliza-a se janelas, ficheiros, estatísticas e parâmetros coincidirem.
    """
    import json
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = cache_path.with_suffix('.json')
    if windows.empty:
        raise ValueError('Não existem janelas para guardar.')
    fingerprint = _cnn_cache_fingerprint(windows, mean, std, feature_kwargs)
    sample_shape = (int(feature_kwargs['n_mels']),
                    1 + (int(round(feature_kwargs['window_seconds'] *
                                   feature_kwargs['sample_rate'])) -
                         int(feature_kwargs['n_fft'])) // int(feature_kwargs['hop_length']))
    expected_shape = (len(windows), *sample_shape)

    if cache_path.exists() and meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding='utf8'))
            current = np.load(cache_path, mmap_mode='r')
            if (metadata.get('fingerprint') == fingerprint and
                    tuple(current.shape) == expected_shape and current.dtype == np.dtype('float32')):
                print(f'Cache reutilizada: {cache_path} — {current.shape}')
                return cache_path
        except (ValueError, OSError, json.JSONDecodeError):
            pass

    # Guardar primeiro como ficheiro temporário; uma execução interrompida
    # não produz uma cache marcada como válida.
    temp_path = cache_path.with_name(cache_path.stem + '_incompleto.npy')
    arr = np.lib.format.open_memmap(temp_path, mode='w+', dtype='float32',
                                    shape=expected_shape)
    try:
        for i, (_, win) in enumerate(windows.iterrows()):
            raw = extract_logmel_window(win, **feature_kwargs)
            processed = normalize_logmel(raw, mean, std)
            if processed.shape != sample_shape:
                raise ValueError(f'Janela {i}: forma {processed.shape}, esperada {sample_shape}.')
            arr[i] = processed
            if progress_every and ((i + 1) % progress_every == 0 or i + 1 == len(windows)):
                print(f'Características: {i + 1}/{len(windows)} janelas')
        arr.flush()
    except Exception:
        del arr
        temp_path.unlink(missing_ok=True)
        raise
    del arr
    temp_path.replace(cache_path)
    meta_path.write_text(json.dumps({'fingerprint': fingerprint,
                                     'shape': expected_shape,
                                     'dtype': 'float32'}, indent=2), encoding='utf8')
    print(f'Cache criada: {cache_path} — {expected_shape}')
    return cache_path


def compute_patient_balanced_window_weights(train_windows, class_weights):
    """Equilibra pacientes *dentro de cada classe*, sem alterar a massa das classes.

    No treino original, cada janela i tem peso w_{c(i)}. Na variante por paciente:

        peso_i = w_{c(i)} * (N_c / P_c) / n_{p(i)}

    N_c = janelas da classe c, P_c = pacientes da classe c e n_p = janelas do
    paciente p. Assim, pacientes da mesma classe têm igual soma de pesos,
    mas a soma total dos pesos de cada classe é igual à experiência original.

    Requer apenas janelas de treino e devolve pesos na MESMA ordem das linhas.
    Os pesos 5/3/1 da WA não são usados aqui.
    """
    required = {'patient_id', 'class_index'}
    if not required.issubset(train_windows.columns):
        raise ValueError(f'Colunas em falta: {required - set(train_windows.columns)}')
    if train_windows.empty:
        raise ValueError('Não existem janelas de treino.')

    frame = train_windows[['patient_id', 'class_index']].copy().reset_index(drop=True)
    if frame['patient_id'].isna().any() or frame['class_index'].isna().any():
        raise ValueError('Identificadores ou classes em falta.')
    frame['patient_id'] = frame['patient_id'].astype(str)
    frame['class_index'] = frame['class_index'].astype(int)
    if not frame['class_index'].isin(range(len(CLASSES))).all():
        raise ValueError('Classes inválidas.')
    if (frame.groupby('patient_id')['class_index'].nunique() != 1).any():
        raise ValueError('Um mesmo paciente não pode ter classes distintas.')

    by_patient = frame.groupby('patient_id', sort=False).agg(
        class_index=('class_index', 'first'),
        n_windows=('class_index', 'size'),
    )
    patient_counts = by_patient['class_index'].value_counts()
    class_window_counts = frame['class_index'].value_counts()
    n_per_patient = frame.groupby('patient_id')['class_index'].transform('size').to_numpy()
    labels = frame['class_index'].to_numpy()

    for c in range(len(CLASSES)):
        if c not in class_weights or c not in patient_counts.index:
            raise ValueError('Todas as classes devem ter pacientes e pesos válidos.')
        if not np.isfinite(float(class_weights[c])) or float(class_weights[c]) <= 0:
            raise ValueError('Peso de classe inválido.')

    weights = np.array([
        float(class_weights[int(c)]) *
        (float(class_window_counts[int(c)]) / float(patient_counts[int(c)])) /
        float(n)
        for c, n in zip(labels, n_per_patient)
    ], dtype='float32')
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('Pesos por paciente inválidos.')

    rows = []
    for c, label in enumerate(CLASSES):
        p_windows = by_patient.loc[by_patient['class_index'] == c, 'n_windows']
        actual = float(weights[labels == c].astype('float64').sum())
        expected = float(class_weights[c]) * int(class_window_counts[c])
        if not np.isclose(actual, expected, atol=1e-3, rtol=2e-6):
            raise AssertionError('A ponderação mudou a massa total de uma classe.')
        rows.append({
            'Classe': label,
            'Pacientes': int(patient_counts[c]),
            'Janelas': int(class_window_counts[c]),
            'Janelas/paciente mín.': int(p_windows.min()),
            'Janelas/paciente mediana': float(p_windows.median()),
            'Janelas/paciente máx.': int(p_windows.max()),
            'Soma dos pesos original': round(expected, 2),
            'Soma dos pesos por paciente': round(actual, 2),
        })
    return weights, pd.DataFrame(rows)


def _make_logmel_batches(cache_path, labels, batch_size=64, shuffle=False,
                         class_weights=None, seed=42, sample_weights=None,
                         input_kind='cnn'):
    """Leitura por mini-batch de uma cache comum (CNN ou LSTM/BiLSTM).

    A cache está em (N, mel, tempo). Apenas cada batch é reorganizado:
    CNN -> (N, mel, tempo, 1); RNN -> (N, tempo, mel).
    Os pesos aplicam-se só ao treino; validação sem ponderação.
    """
    from tensorflow import keras
    features = np.load(cache_path, mmap_mode='r')
    labels = np.asarray(labels, dtype='int32')
    if features.ndim != 3 or features.shape[0] != len(labels):
        raise ValueError('As características e os rótulos não estão alinhados.')
    if batch_size < 1:
        raise ValueError('batch_size deve ser positivo.')
    if input_kind not in ('cnn', 'rnn'):
        raise ValueError("input_kind deve ser 'cnn' ou 'rnn'.")
    if sample_weights is not None and class_weights is not None:
        raise ValueError('Fornecer class_weights OU sample_weights, nunca ambos.')
    weights = None
    if sample_weights is not None:
        weights = np.asarray(sample_weights, dtype='float32')
        if (weights.ndim != 1 or len(weights) != len(labels)
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError('sample_weights deve ter um peso positivo e finito por janela.')
    elif class_weights is not None:
        weights = np.array([class_weights[int(label)] for label in labels], dtype='float32')
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('Pesos das classes inválidos.')

    class LogMelSequence(keras.utils.Sequence):
        def __init__(self):
            super().__init__()
            self.indices = np.arange(len(labels))
            self.rng = np.random.default_rng(seed)
            self.epoch = 0
            if shuffle:
                self.rng.shuffle(self.indices)

        def __len__(self):
            return (len(labels) + batch_size - 1) // batch_size

        def __getitem__(self, idx):
            batch_indices = self.indices[idx * batch_size:(idx + 1) * batch_size]
            x = np.asarray(features[batch_indices], dtype='float32')
            x = x[..., np.newaxis] if input_kind == 'cnn' else x.transpose(0, 2, 1)
            y = labels[batch_indices]
            return (x, y, weights[batch_indices]) if weights is not None else (x, y)

        def on_epoch_end(self):
            self.epoch += 1
            if shuffle:
                self.rng.shuffle(self.indices)

    return LogMelSequence()


def make_cnn_batches(cache_path, labels, batch_size=64, shuffle=False,
                     class_weights=None, seed=42, sample_weights=None):
    """Interface original da CNN, preservada para as experiências 1–5."""
    return _make_logmel_batches(cache_path, labels, batch_size, shuffle,
                                class_weights, seed, sample_weights, input_kind='cnn')


def make_rnn_batches(cache_path, labels, batch_size=64, shuffle=False,
                     class_weights=None, seed=42):
    """Mesma cache, mas cada batch é transposto para (N, tempo, mel)."""
    return _make_logmel_batches(cache_path, labels, batch_size, shuffle,
                                class_weights, seed, input_kind='rnn')


def build_cnn_2d(input_shape=(64, 122, 1), num_classes=3, learning_rate=3e-4,
                 l2_strength=1e-4):
    """CNN 2D de três blocos, com dimensões moderadas para o CirCor público."""
    from tensorflow import keras
    layers = keras.layers
    regularizer = keras.regularizers.l2(l2_strength)
    inputs = keras.Input(shape=input_shape, name='logmel_4s')
    x = inputs
    for block, (filters, dropout) in enumerate(((32, 0.10), (64, 0.20), (128, 0.25)), start=1):
        x = layers.Conv2D(filters, (3, 3), padding='same', use_bias=False,
                          kernel_regularizer=regularizer, name=f'conv_{block}')(x)
        x = layers.BatchNormalization(name=f'batch_norm_{block}')(x)
        x = layers.Activation('relu', name=f'relu_{block}')(x)
        x = layers.MaxPooling2D((2, 2), name=f'pool_{block}')(x)
        x = layers.Dropout(dropout, name=f'dropout_{block}')(x)
    x = layers.GlobalAveragePooling2D(name='global_average_pooling')(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizer,
                     name='dense_64')(x)
    x = layers.Dropout(0.35, name='dropout_final')(x)
    output = layers.Dense(num_classes, activation='softmax', name='murmur_probs')(x)
    model = keras.Model(inputs, output, name='CNN2D_Heart_Murmur')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def plot_cnn_histories(histories):
    """Curvas de loss e accuracy, com treino e validação, para cada experiência."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        series = history.history if hasattr(history, 'history') else history
        for ax, key in ((axes[0], 'loss'), (axes[1], 'accuracy')):
            ax.plot(series[key], label=f'{name} — treino')
            ax.plot(series[f'val_{key}'], '--', label=f'{name} — validação')
    axes[0].set(title='Evolução da perda (loss)', xlabel='Época', ylabel='Loss')
    axes[1].set(title='Evolução da accuracy por janela', xlabel='Época', ylabel='Accuracy')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def _predict_logmel_window_probabilities(model, cache_path, batch_size=128,
                                         input_kind='cnn'):
    """Probabilidades na ordem original das janelas, sem carregar toda a cache."""
    if input_kind not in ('cnn', 'rnn') or batch_size < 1:
        raise ValueError('Tipo de entrada ou batch_size inválido.')
    features = np.load(cache_path, mmap_mode='r')
    if len(features) == 0:
        raise ValueError('A cache está vazia.')
    probs = []
    for start in range(0, len(features), batch_size):
        x = np.asarray(features[start:start + batch_size], dtype='float32')
        x = x[..., np.newaxis] if input_kind == 'cnn' else x.transpose(0, 2, 1)
        probs.append(model.predict(x, verbose=0))
    return np.concatenate(probs, axis=0)


def predict_cnn_window_probabilities(model, cache_path, batch_size=128):
    return _predict_logmel_window_probabilities(model, cache_path, batch_size, 'cnn')


def predict_rnn_window_probabilities(model, cache_path, batch_size=128):
    return _predict_logmel_window_probabilities(model, cache_path, batch_size, 'rnn')


def cnn_patient_predictions(windows, probabilities):
    """Média janela->gravação e média gravação->paciente; devolve uma classe/paciente.

    Agregar primeiro por gravação impede que uma auscultação longa domine a decisão.
    """
    probs = np.asarray(probabilities, dtype='float64')
    if probs.shape != (len(windows), len(CLASSES)) or not np.isfinite(probs).all():
        raise ValueError('Probabilidades inválidas ou desalinhadas com as janelas.')
    if (probs < -1e-6).any() or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError('Esperadas probabilidades softmax válidas.')
    cols = [f'p_{label}' for label in CLASSES]
    frame = windows[['patient_id', 'filename', 'murmur']].reset_index(drop=True).copy()
    frame['patient_id'] = frame['patient_id'].astype(str)
    for j, col in enumerate(cols):
        frame[col] = probs[:, j]
    if (frame.groupby('patient_id')['murmur'].nunique() != 1).any():
        raise ValueError('Um paciente tem rótulos verdadeiros diferentes.')
    by_rec = frame.groupby(['patient_id', 'filename'])[cols].mean()
    by_patient = by_rec.groupby(level='patient_id').mean()
    truth = frame.groupby('patient_id')['murmur'].first().reindex(by_patient.index)
    pred = np.asarray(CLASSES, dtype=object)[by_patient[cols].to_numpy().argmax(axis=1)]
    out = by_patient.copy()
    out.insert(0, 'murmur', truth)
    out['prediction'] = pred
    out['n_recordings'] = by_rec.groupby(level='patient_id').size()
    out['n_windows'] = frame.groupby('patient_id').size()
    return out.reset_index()


def cnn_patient_metrics(predictions):
    """Métrica oficial WA, matriz (prevista x verdadeira), F1 e recall por classe."""
    from sklearn.metrics import confusion_matrix, classification_report
    required = {'patient_id', 'murmur', 'prediction'}
    if not required.issubset(predictions.columns):
        raise ValueError(f'Colunas em falta: {required - set(predictions.columns)}')
    if predictions['patient_id'].duplicated().any() or predictions.empty:
        raise ValueError('É necessária uma única linha por paciente.')
    if (not predictions['murmur'].isin(CLASSES).all()
            or not predictions['prediction'].isin(CLASSES).all()):
        raise ValueError('Classes desconhecidas.')
    true = predictions['murmur'].to_numpy()
    pred = predictions['prediction'].to_numpy()
    matrix = confusion_matrix(true, pred, labels=CLASSES).T
    cm = pd.DataFrame(matrix,
                      index=pd.Index(CLASSES, name='Prevista'),
                      columns=pd.Index(CLASSES, name='Verdadeira'))
    clinical = np.array([5.0, 3.0, 1.0])
    denominator = (clinical * matrix.sum(axis=0)).sum()
    wa = float((clinical * np.diag(matrix)).sum() / denominator)
    report = classification_report(true, pred, labels=CLASSES, output_dict=True,
                                   zero_division=0)
    summary = {
        'weighted_accuracy': wa,
        'accuracy': float((true == pred).mean()),
        'f1_macro': float(report['macro avg']['f1-score']),
        'recall_present': float(report['Present']['recall']),
        'recall_unknown': float(report['Unknown']['recall']),
        'recall_absent': float(report['Absent']['recall']),
    }
    detail = pd.DataFrame({
        'classe': CLASSES,
        'precisão': [report[c]['precision'] for c in CLASSES],
        'recall': [report[c]['recall'] for c in CLASSES],
        'F1': [report[c]['f1-score'] for c in CLASSES],
        'pacientes': [int(report[c]['support']) for c in CLASSES],
    })
    return summary, cm, detail


def plot_cnn_confusion_matrix(cm, title='Matriz de confusão — validação (pacientes)'):
    """Mantém a convenção do desafio: linhas previstas e colunas verdadeiras."""
    matrix = cm.to_numpy()
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    ax.imshow(matrix, cmap='Blues')
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
    ax.set(xticks=range(len(CLASSES)), yticks=range(len(CLASSES)),
           xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel='Classe verdadeira', ylabel='Classe prevista', title=title)
    fig.tight_layout()
    plt.show()


# ============================================================================
# Diagnóstico das tentativas incrementais da CNN (validação por paciente)
# ============================================================================

def compare_cnn_patient_predictions(reference, candidate):
    """Compara duas CNN nos MESMOS pacientes, sem recalcular ou reajustar rótulos.

    Produz uma linha por classe verdadeira: pacientes avaliados, acertos antes,
    acertos depois e diferença. Útil para perceber se uma melhoria global da
    weighted accuracy corresponde a mais acertos em Present/Unknown/Absent.

    Ambos os DataFrames devem ter colunas patient_id, murmur e prediction.
    """
    required = {'patient_id', 'murmur', 'prediction'}
    for name, frame in [('referência', reference), ('candidata', candidate)]:
        if not required.issubset(frame.columns):
            raise ValueError(f'{name}: faltam {required - set(frame.columns)}')
        if frame.empty or frame['patient_id'].isna().any() or frame['patient_id'].duplicated().any():
            raise ValueError(f'{name}: são necessários patient_id únicos e não nulos.')
        if not frame['murmur'].isin(CLASSES).all() or not frame['prediction'].isin(CLASSES).all():
            raise ValueError(f'{name}: classes desconhecidas.')

    left = reference[list(required)].copy()
    right = candidate[list(required)].copy()
    left['patient_id'] = left['patient_id'].astype(str)
    right['patient_id'] = right['patient_id'].astype(str)
    merged = left.merge(right, on='patient_id', how='outer',
                        suffixes=('_antes', '_depois'), validate='one_to_one',
                        indicator=True)
    if not (merged['_merge'] == 'both').all():
        raise ValueError('As experiências têm de avaliar exatamente os mesmos pacientes.')
    if not (merged['murmur_antes'] == merged['murmur_depois']).all():
        raise ValueError('Os rótulos verdadeiros são incompatíveis entre experiências.')

    rows = []
    for label in CLASSES:
        group = merged.loc[merged['murmur_antes'] == label]
        before = int((group['prediction_antes'] == label).sum())
        after = int((group['prediction_depois'] == label).sum())
        rows.append({'Classe': label, 'Pacientes': len(group),
                     'Acertos anteriores': before, 'Acertos novos': after,
                     'Diferença': after - before})
    return pd.DataFrame(rows)

# ============================================================================
# RNN (LSTM e BiLSTM) — reutiliza as mesmas características e métricas da CNN
# ============================================================================

def build_rnn_model(input_shape=(122, 64), num_classes=3,
                    bidirectional=False, learning_rate=3e-4, l2_strength=1e-4,
                    use_temporal_pooling=True, bidirectional_units=32):
    """Arquitetura RNN comum às quatro experiências da secção 7.

    R1: LSTM(64), pooling 122 -> 61; R2: BiLSTM(32 por direção), pooling.
    R3: LSTM(64), sem pooling; R4: BiLSTM(40 por direção), pooling.
    Defaults preservam exatamente as configurações originais R1 e R2.
    """
    from tensorflow import keras
    if bidirectional_units < 1:
        raise ValueError('bidirectional_units deve ser positivo.')
    layers = keras.layers
    reg = keras.regularizers.l2(l2_strength)
    inputs = keras.Input(shape=input_shape, name='logmel_temporal_4s')
    x = (layers.AveragePooling1D(pool_size=2, name='reducao_temporal')(inputs)
         if use_temporal_pooling else inputs)
    recurrent = layers.LSTM(bidirectional_units if bidirectional else 64,
                            kernel_regularizer=reg, name='lstm')
    x = (layers.Bidirectional(recurrent, name='bilstm')(x)
         if bidirectional else recurrent(x))
    x = layers.LayerNormalization(name='layer_norm')(x)
    x = layers.Dropout(0.30, name='dropout_recurrent')(x)
    x = layers.Dense(32, activation='relu', kernel_regularizer=reg,
                     name='dense_32')(x)
    x = layers.Dropout(0.20, name='dropout_final')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='murmur_probs')(x)
    name = 'RNN_BiLSTM_Heart_Murmur' if bidirectional else 'RNN_LSTM_Heart_Murmur'
    model = keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate,
                                                  clipnorm=1.0),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# A agregação e as métricas não dependem da arquitetura da rede.
patient_predictions_from_windows = cnn_patient_predictions
patient_metrics = cnn_patient_metrics
plot_patient_confusion_matrix = plot_cnn_confusion_matrix
plot_training_histories = plot_cnn_histories
compare_patient_predictions = compare_cnn_patient_predictions


# ============================================================================
# Validação comum, ensemble e gráficos resumidos (CNN / RNN / teste)
# ============================================================================

def validate_patient_predictions(frame, expected_patients):
    """Confirma uma previsão e três probabilidades por paciente da partição esperada.

    Não usa o conjunto de teste para treino ou seleção. Funciona igualmente com
    validação, teste interno e qualquer partição rotulada explicitamente fornecida.
    """
    required = {'patient_id', 'murmur', 'prediction'} | {f'p_{c}' for c in CLASSES}
    if not required.issubset(frame.columns):
        raise ValueError(f'Faltam colunas das previsões: {sorted(required - set(frame.columns))}')
    if not {'patient_id', 'murmur'}.issubset(expected_patients.columns):
        raise ValueError('A partição esperada precisa de patient_id e murmur.')
    actual = frame.copy()
    expected = expected_patients[['patient_id', 'murmur']].copy()
    if (actual['patient_id'].isna().any() or expected['patient_id'].isna().any() or
        actual['patient_id'].duplicated().any() or expected['patient_id'].duplicated().any() or
        len(actual) != len(expected) or len(expected) == 0):
        raise ValueError('É necessária uma única previsão para cada paciente esperado.')
    actual['patient_id'] = actual['patient_id'].astype(str)
    expected['patient_id'] = expected['patient_id'].astype(str)
    if (not actual['murmur'].isin(CLASSES).all() or
            not actual['prediction'].isin(CLASSES).all() or
            not expected['murmur'].isin(CLASSES).all()):
        raise ValueError('Diagnóstico ou previsão de classe desconhecida.')
    matched = expected.merge(actual[['patient_id', 'murmur']], on='patient_id',
                             how='outer', validate='one_to_one', indicator=True,
                             suffixes=('_esperado', '_obtido'))
    if (not matched['_merge'].eq('both').all() or
            not matched['murmur_esperado'].eq(matched['murmur_obtido']).all()):
        raise ValueError('Os pacientes ou rótulos não correspondem à partição esperada.')
    cols = [f'p_{c}' for c in CLASSES]
    try:
        probs = actual[cols].to_numpy(dtype='float64')
    except (ValueError, TypeError) as exc:
        raise ValueError('As probabilidades não são numéricas.') from exc
    if (not np.isfinite(probs).all() or (probs < -1e-6).any() or
            (probs > 1.000001).any() or
            not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)):
        raise ValueError('Probabilidades softmax inválidas.')
    derived = np.asarray(CLASSES)[probs.argmax(axis=1)]
    if not np.array_equal(actual['prediction'].to_numpy(), derived):
        raise ValueError('A classe prevista não corresponde ao argmax das probabilidades.')
    return actual.sort_values('patient_id').reset_index(drop=True)


def combine_patient_probabilities(cnn_frame, rnn_frame, weight_cnn, *, expected_patients):
    """Média ponderada das probabilidades já agregadas por paciente.

    O conjunto esperado é obrigatório para não misturar validação e teste.
    """
    if not np.isfinite(weight_cnn) or not 0 <= weight_cnn <= 1:
        raise ValueError('O peso da CNN tem de pertencer ao intervalo [0, 1].')
    a = validate_patient_predictions(cnn_frame, expected_patients)
    b = validate_patient_predictions(rnn_frame, expected_patients)
    cols = [f'p_{c}' for c in CLASSES]
    joined = a[['patient_id', 'murmur', *cols]].merge(
        b[['patient_id', 'murmur', *cols]], on='patient_id', how='inner',
        suffixes=('_cnn', '_rnn'), validate='one_to_one')
    if (len(joined) != len(a) or len(joined) != len(b) or
            not joined['murmur_cnn'].eq(joined['murmur_rnn']).all()):
        raise ValueError('As duas redes têm de avaliar os mesmos pacientes.')
    pa = joined[[f'{c}_cnn' for c in cols]].to_numpy(dtype=float)
    pb = joined[[f'{c}_rnn' for c in cols]].to_numpy(dtype=float)
    probabilities = weight_cnn * pa + (1 - weight_cnn) * pb
    combined = pd.DataFrame(probabilities, columns=cols)
    combined.insert(0, 'patient_id', joined['patient_id'].to_numpy())
    combined.insert(1, 'murmur', joined['murmur_cnn'].to_numpy())
    combined['prediction'] = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
    return validate_patient_predictions(combined, expected_patients)


def plot_wa_comparison(results, title, *, figsize=None):
    """Gráfico horizontal único de Weighted Accuracy a partir de métricas por modelo.

    Aceita uma tabela com coluna weighted_accuracy, indexada pelo nome do modelo.
    """
    if not isinstance(results, pd.DataFrame) or 'weighted_accuracy' not in results:
        raise ValueError('É preciso um DataFrame com weighted_accuracy.')
    vals = pd.to_numeric(results['weighted_accuracy'], errors='raise').to_numpy(dtype=float)
    if not len(vals) or not np.isfinite(vals).all() or ((vals < 0) | (vals > 1)).any():
        raise ValueError('Weighted Accuracy inválida.')
    if figsize is None:
        figsize = (11, max(3.4, 0.43 * len(vals) + 1.1))
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(results.index.astype(str), vals)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel='Weighted Accuracy por paciente', title=title)
    for i, value in enumerate(vals):
        ax.text(min(value + 0.01, 0.92), i, f'{value:.2%}', va='center', fontsize=9)
    ax.grid(axis='x', alpha=0.2)
    fig.tight_layout()
    plt.show()


# ============================================================================
# Inferência em pacientes SEM rótulos (bónus)
# Reutiliza a segmentação e a normalização da experiência principal.
# ============================================================================

def build_unlabelled_recordings(audio_dir):
    """Descobre WAV no conjunto oculto (sem consultar rótulos).

    Assume a nomenclatura CirCor <patient_id>_<auscultation>.wav. A identificação
    do paciente é obtida antes do primeiro underscore, tal como no conjunto público.
    Aceita também subpastas sem confundir ficheiros homónimos.
    """
    audio_dir = Path(audio_dir)
    if not audio_dir.is_dir():
        raise FileNotFoundError(f'Pasta dos WAV ocultos não encontrada: {audio_dir}')
    files = sorted(p for p in audio_dir.rglob('*.wav') if p.is_file())
    if not files:
        raise FileNotFoundError(f'Não foram encontrados ficheiros WAV em {audio_dir}')
    rows = []
    for path in files:
        stem = path.stem
        patient_id = stem.split('_', 1)[0].strip()
        if not patient_id:
            raise ValueError(f'Nome WAV sem identificador de paciente: {path}')
        rows.append({
            'path': path,
            'filename': path.relative_to(audio_dir).as_posix(),
            'patient_id': patient_id,
            'location': stem.split('_', 1)[1] if '_' in stem else 'N/A',
        })
    recordings = pd.DataFrame(rows)
    if recordings['filename'].duplicated().any():
        raise ValueError('Há gravações com identificadores duplicados no conjunto oculto.')
    return recordings


def aggregate_unlabelled_patient_probabilities(windows, probabilities):
    """Média janela->gravação->paciente, idêntica à avaliação rotulada.

    Retorna apenas patient_id,murmur no formato exigido para submissão.
    Nenhum diagnóstico verdadeiro é usado na inferência.
    """
    required = {'patient_id', 'filename'}
    if not required.issubset(windows.columns) or windows.empty:
        raise ValueError('É necessário um manifesto não vazio com patient_id e filename.')
    if windows[['patient_id', 'filename']].isna().any().any():
        raise ValueError('Existem identificadores ausentes na lista de janelas.')
    probabilities = np.asarray(probabilities, dtype='float64')
    if (probabilities.shape != (len(windows), len(CLASSES)) or
            not np.isfinite(probabilities).all() or
            (probabilities < -1e-6).any() or
            (probabilities > 1.000001).any() or
            not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3)):
        raise ValueError('Probabilidades softmax inválidas ou desalinhadas.')
    cols = [f'p_{name}' for name in CLASSES]
    frame = windows[['patient_id', 'filename']].copy().reset_index(drop=True)
    frame['patient_id'] = frame['patient_id'].astype(str)
    for index, col in enumerate(cols):
        frame[col] = probabilities[:, index]
    by_recording = frame.groupby(['patient_id', 'filename'])[cols].mean()
    by_patient = by_recording.groupby(level='patient_id').mean()
    predictions = pd.DataFrame({
        'patient_id': by_patient.index.to_numpy(dtype=str),
        'murmur': np.asarray(CLASSES)[by_patient.to_numpy().argmax(axis=1)],
    })
    if (predictions['patient_id'].duplicated().any() or
            not predictions['murmur'].isin(CLASSES).all()):
        raise AssertionError('Cada paciente tem de receber exatamente uma classe válida.')
    return predictions[['patient_id', 'murmur']]
