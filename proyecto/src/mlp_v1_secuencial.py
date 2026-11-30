import os


for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
    os.environ[variable] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_DYNAMIC'] = 'FALSE'
os.environ['MKL_DYNAMIC'] = 'FALSE'

import time
import csv
import json
import platform
import sys
from pathlib import Path
from statistics import mean, stdev
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

ENTRADA, OCULTA, SALIDA = 784, 128, 10
LEARNING_RATE = 0.01
EPOCAS = 5
BATCH_SIZE = 128
SEMILLAS = (42, 43, 44, 45, 46)
ETAPAS = ('seleccion_lote', 'forward_oculta', 'forward_salida_softmax',
          'perdida', 'backward_salida', 'backward_oculta', 'actualizacion',
          'otros')


def cargar_datos():
    # Si TensorFlow esta instalado lo usa; si no (ej. cp-env en WSL2), carga los mismos IDX oficiales.
    try:
        from tensorflow.keras.datasets import fashion_mnist
        (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
        X_train = X_train.reshape(-1, ENTRADA).astype(np.float64) / 255.0
        X_test = X_test.reshape(-1, ENTRADA).astype(np.float64) / 255.0
    except ImportError:
        from dataset import load_fashion_mnist
        (X_train, y_train), (X_test, y_test) = load_fashion_mnist(dtype=np.float64)
    if (X_train.shape != (60000, ENTRADA) or X_test.shape != (10000, ENTRADA)
            or y_train.shape != (60000,) or y_test.shape != (10000,)):
        raise ValueError('Dimensiones inesperadas de Fashion-MNIST')
    for X, y in ((X_train, y_train), (X_test, y_test)):
        if not np.isfinite(X).all() or X.min() < 0 or X.max() > 1:
            raise ValueError('Imagenes no normalizadas')
        if not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= SALIDA:
            raise ValueError('Etiquetas invalidas')
    return X_train, y_train, X_test, y_test


def inicializar(semilla, entrada=ENTRADA, oculta=OCULTA, salida=SALIDA):
    # RandomState conserva la inicializacion original para la semilla 42.
    rng = np.random.RandomState(semilla)
    W1 = rng.randn(entrada, oculta) * 0.01
    b1 = np.zeros((1, oculta))
    W2 = rng.randn(oculta, salida) * 0.01
    b2 = np.zeros((1, salida))
    return W1, b1, W2, b2


def forward_oculta(X, W1, b1):
    z1 = X @ W1 + b1
    return z1, np.maximum(0, z1)


def forward_salida(a1, W2, b2):
    z2 = a1 @ W2 + b2
    z2 -= np.max(z2, axis=1, keepdims=True)
    exp = np.exp(z2)
    suma = np.sum(exp, axis=1, keepdims=True)
    return z2, suma, exp / suma


def perdida(z2, suma, y):
    return float(np.mean(np.log(suma[:, 0]) - z2[np.arange(len(y)), y]))


def backward_salida(pred, y, a1):
    dz2 = pred.copy()
    dz2[np.arange(len(y)), y] -= 1
    dz2 /= len(y)
    return dz2, a1.T @ dz2, np.sum(dz2, axis=0, keepdims=True)


def backward_oculta(dz2, W2, z1, X):
    da1 = dz2 @ W2.T
    dz1 = da1 * (z1 > 0)
    return X.T @ dz1, np.sum(dz1, axis=0, keepdims=True)


def calcular_gradientes(X, y, parametros):
    # Unidad de trabajo util para validar y para la futura version PCAM.
    W1, b1, W2, b2 = parametros
    z1, a1 = forward_oculta(X, W1, b1)
    z2, suma, pred = forward_salida(a1, W2, b2)
    L = perdida(z2, suma, y)
    dz2, dW2, db2 = backward_salida(pred, y, a1)
    dW1, db1 = backward_oculta(dz2, W2, z1, X)
    return L, (dW1, db1, dW2, db2)


def verificar_correctitud():
    rng = np.random.RandomState(123)
    X = rng.uniform(0.1, 1.0, (7, 4))
    y = np.array([0, 1, 2, 0, 2, 1, 0])
    p = inicializar(7, 4, 5, 3)
    # Mantener las activaciones lejos del punto no diferenciable de ReLU.
    p[1][:] = np.array([[0.2, -0.2, 0.2, -0.2, 0.2]])
    _, a1 = forward_oculta(X, p[0], p[1])
    z2, suma, pred = forward_salida(a1, p[2], p[3])
    np.testing.assert_allclose(pred.sum(axis=1), 1, rtol=0, atol=1e-12)
    L, grads = calcular_gradientes(X, y, p)
    # Diferencias centrales para todos los parametros de la red pequena.
    eps = 1e-5
    for param, grad in zip(p, grads):
        if param.shape != grad.shape:
            raise AssertionError('Gradiente con dimension incorrecta')
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            lp, _ = calcular_gradientes(X, y, p)
            param[idx] = original - eps
            lm, _ = calcular_gradientes(X, y, p)
            param[idx] = original
            np.testing.assert_allclose(grad[idx], (lp-lm)/(2*eps),
                                       rtol=1e-4, atol=1e-7)

    l1, g1 = calcular_gradientes(X[:3], y[:3], p)
    l2, g2 = calcular_gradientes(X[3:], y[3:], p)
    np.testing.assert_allclose(L, (3*l1+4*l2)/7, atol=1e-12)
    for g, a, b in zip(grads, g1, g2):
        np.testing.assert_allclose(g, (3*a+4*b)/7, rtol=1e-10, atol=1e-12)
    # Un paso pequeno debe disminuir la perdida de este lote de prueba.
    nuevo = tuple(param - LEARNING_RATE*g for param, g in zip(p, grads))
    if calcular_gradientes(X, y, nuevo)[0] >= L:
        raise AssertionError('La perdida no disminuyo en la prueba controlada')


def entrenar(X_train, y_train, semilla, perfilado=False,
             epocas=EPOCAS, batch_size=BATCH_SIZE, oculta=OCULTA):
    W1, b1, W2, b2 = inicializar(semilla, entrada=X_train.shape[1], oculta=oculta, salida=SALIDA)
    tiempos = dict.fromkeys(ETAPAS, 0.0)
    historial = []
    actualizaciones = 0
    reloj = time.perf_counter
    inicio = reloj()
    for _ in range(epocas):
        perdida_total = 0.0
        # Orden fijo, igual al original, para ambas modalidades.
        for i in range(0, len(X_train), batch_size):
            if perfilado: t = reloj()
            X = X_train[i:i + batch_size]
            y = y_train[i:i + batch_size]
            n = len(X)
            if perfilado:
                tiempos['seleccion_lote'] += reloj() - t
                t = reloj()
            z1, a1 = forward_oculta(X, W1, b1)
            if perfilado:
                tiempos['forward_oculta'] += reloj() - t
                t = reloj()
            z2, suma, pred = forward_salida(a1, W2, b2)
            if perfilado:
                tiempos['forward_salida_softmax'] += reloj() - t
                t = reloj()
            loss = perdida(z2, suma, y)
            perdida_total += loss * n
            if perfilado:
                tiempos['perdida'] += reloj() - t
                t = reloj()
            dz2, dW2, db2 = backward_salida(pred, y, a1)
            if perfilado:
                tiempos['backward_salida'] += reloj() - t
                t = reloj()
            dW1, db1 = backward_oculta(dz2, W2, z1, X)
            if perfilado:
                tiempos['backward_oculta'] += reloj() - t
                t = reloj()
            W1 -= LEARNING_RATE * dW1
            b1 -= LEARNING_RATE * db1
            W2 -= LEARNING_RATE * dW2
            b2 -= LEARNING_RATE * db2
            if perfilado:
                tiempos['actualizacion'] += reloj() - t
            actualizaciones += 1
        historial.append(perdida_total / len(X_train))
    duracion = reloj() - inicio
    if perfilado:
        # Tiempo no atribuido: ciclos, control e instrumentacion, entre otros.
        tiempos['otros'] = duracion - sum(tiempos.values())
    parametros = (W1, b1, W2, b2)
    if not all(np.isfinite(p).all() for p in parametros) or not np.isfinite(historial).all():
        raise FloatingPointError('Entrenamiento no finito')
    return parametros, {'semilla': semilla, 'tiempo_s': duracion,
                        'loss_epocas': historial, 'loss_final': historial[-1],
                        'actualizaciones': actualizaciones,
                        'imagenes_s': epocas * len(X_train) / duracion,
                        'perfil_s': tiempos if perfilado else None}


def evaluar(X, y, parametros):
    W1, b1, W2, b2 = parametros
    inicio = time.perf_counter()
    _, a1 = forward_oculta(X, W1, b1)
    z2, suma, pred = forward_salida(a1, W2, b2)
    accuracy = float(np.mean(np.argmax(pred, axis=1) == y) * 100)
    test_loss = perdida(z2, suma, y)
    return {'accuracy_pct': accuracy, 'test_loss': test_loss,
            'evaluacion_s': time.perf_counter() - inicio}


def estadistica(valores):
    return {'promedio': mean(valores), 'desviacion_muestral': stdev(valores)}


def ejecutar_experimento(X_train, y_train, X_test, y_test, epocas=EPOCAS):
    resultados = {'base': [], 'perfilado': []}
    # Calentamiento descartado: una pasada de gradientes con un lote real.
    calcular_gradientes(X_train[:BATCH_SIZE], y_train[:BATCH_SIZE], inicializar(0))
    for rep, semilla in enumerate(SEMILLAS):
        # Alternar orden para reducir el sesgo sistematico por calentamiento.
        orden = ('base', 'perfilado') if rep % 2 == 0 else ('perfilado', 'base')
        modelos = {}
        for modo in orden:
            p, r = entrenar(X_train, y_train, semilla, modo == 'perfilado', epocas)
            r.update(evaluar(X_test, y_test, p))
            r['repeticion'] = rep + 1
            resultados[modo].append(r)
            modelos[modo] = p
            print(f'{modo:10} | rep {rep+1}/5 | semilla {semilla} | '
                  f'{r["tiempo_s"]:.4f} s | loss {r["loss_final"]:.6f} | '
                  f'accuracy {r["accuracy_pct"]:.2f}% ', flush=True)
        # El perfilado no debe alterar el aprendizaje.
        for a, b in zip(modelos['base'], modelos['perfilado']):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(resultados['base'][-1]['loss_epocas'],
                                   resultados['perfilado'][-1]['loss_epocas'],
                                   rtol=1e-10, atol=1e-12)
    return resultados


def resumir(resultados):
    resumen = {}
    for modo, filas in resultados.items():
        resumen[modo] = {k: estadistica([r[k] for r in filas]) for k in
                         ('tiempo_s', 'loss_final', 'accuracy_pct', 'test_loss',
                          'evaluacion_s', 'imagenes_s')}
        resumen[modo]['loss_epocas'] = [estadistica([r['loss_epocas'][i] for r in filas])
                                         for i in range(len(filas[0]['loss_epocas']))]
    perfil = resultados['perfilado']
    resumen['etapas'] = {k: {'segundos': estadistica([r['perfil_s'][k] for r in perfil]),
                            'porcentaje': estadistica([100*r['perfil_s'][k]/r['tiempo_s']
                                                       for r in perfil])} for k in ETAPAS}
    resumen['sobrecarga_perfil_pct'] = estadistica([
        100*(p['tiempo_s']/b['tiempo_s']-1)
        for b, p in zip(resultados['base'], perfil)])
    return resumen


def guardar_resultados(resultados, resumen, metadata, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    with (carpeta / 'resultados.json').open('w', encoding='utf-8') as f:
        json.dump({'configuracion': metadata, 'repeticiones': resultados,
                   'resumen': resumen}, f, indent=2, ensure_ascii=False)
    campos = ['modo', 'repeticion', 'semilla', 'tiempo_s', 'accuracy_pct', 'loss_final',
              'test_loss', 'evaluacion_s', 'imagenes_s', 'actualizaciones']
    campos += [f'loss_epoca_{i+1}' for i in range(len(resultados['base'][0]['loss_epocas']))]
    campos += [k+'_s' for k in ETAPAS]
    with (carpeta / 'repeticiones.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for modo, filas in resultados.items():
            for r in filas:
                fila = {k: r[k] for k in campos if k in r}
                fila['modo'] = modo
                fila.update({f'loss_epoca_{i+1}': v for i, v in enumerate(r['loss_epocas'])})
                if r['perfil_s'] is not None:
                    fila.update({k+'_s': v for k, v in r['perfil_s'].items()})
                w.writerow(fila)
    with (carpeta / 'perfil.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['etapa', 'promedio_s', 'desviacion_s', 'promedio_pct', 'desviacion_pct'])
        for k, v in resumen['etapas'].items():
            w.writerow([k, v['segundos']['promedio'], v['segundos']['desviacion_muestral'],
                        v['porcentaje']['promedio'], v['porcentaje']['desviacion_muestral']])


def imprimir_resumen(resumen):
    for modo in ('base', 'perfilado'):
        print(f'\n{modo.upper()} (promedio +/- desviacion muestral)')
        for k in ('tiempo_s', 'accuracy_pct', 'loss_final', 'test_loss',
                  'evaluacion_s', 'imagenes_s'):
            v = resumen[modo][k]
            print(f'{k:20} {v["promedio"]:12.6f} +/- {v["desviacion_muestral"]:.6f}')
    print('\nPERFIL: etapa                          segundos +/- DE       porcentaje +/- DE')
    for k, v in sorted(resumen['etapas'].items(),
                       key=lambda par: par[1]['segundos']['promedio'], reverse=True):
        s, p = v['segundos'], v['porcentaje']
        print(f'{k:30} {s["promedio"]:9.4f} +/- {s["desviacion_muestral"]:8.4f} '
              f'{p["promedio"]:8.2f}% +/- {p["desviacion_muestral"]:.2f}')
    v = resumen['sobrecarga_perfil_pct']
    print(f'\nSobrecarga observada del perfil: {v["promedio"]:.2f}% +/- '
          f'{v["desviacion_muestral"]:.2f}%')


def comprobar_hilos():
    pools = threadpool_info()
    blas = [p for p in pools if p.get('user_api') == 'blas']
    if not blas:
        raise RuntimeError('No se detecto BLAS: no se puede verificar el limite de hilos.')
    if any(p.get('num_threads') != 1 for p in pools):
        raise RuntimeError(f'Hay pools numericos que no estan limitados a un hilo: {pools}')
    return pools


def main():
    if sys.argv[1:] == ['--self-test']:
        with threadpool_limits(limits=1):
            comprobar_hilos()
            verificar_correctitud()
        print('Pruebas de correctitud superadas.')
        return
    if sys.argv[1:]:
        raise SystemExit('Uso: python mlp_v1_secuencial.py [--self-test]')
    X_train, y_train, X_test, y_test = cargar_datos()
    with threadpool_limits(limits=1):
        pools = comprobar_hilos()
        verificar_correctitud()
        print('Pruebas de correctitud superadas; BLAS verificado: 1 hilo.')
        resultados = ejecutar_experimento(X_train, y_train, X_test, y_test)
        comprobar_hilos()
    resumen = resumir(resultados)
    tf_ver = sys.modules['tensorflow'].__version__ if 'tensorflow' in sys.modules else 'no instalado (IDX directo)'
    metadata = {'arquitectura': [ENTRADA, OCULTA, SALIDA], 'epocas': EPOCAS,
                'batch_size': BATCH_SIZE, 'learning_rate': LEARNING_RATE,
                'semillas': SEMILLAS, 'dtype': 'float64', 'shuffle': False,
                'dataset': 'Fashion-MNIST', 'train_n': len(X_train), 'test_n': len(X_test),
                'python': platform.python_version(), 'numpy': np.__version__,
                'tensorflow': tf_ver,
                'sistema': platform.platform(), 'cpu': platform.processor(),
                'cpu_logicos': os.cpu_count(), 'pools': pools,
                'orden_experimentos': 'alternado base/perfilado',
                'repeticiones_por_modo': len(SEMILLAS)}
    imprimir_resumen(resumen)
    # Una carpeta nueva por ejecucion, sin sobrescribir mediciones previas.
    carpeta = Path('resultados_secuencial') / str(time.time_ns())
    guardar_resultados(resultados, resumen, metadata, carpeta)
    print(f'\nResultados guardados en: {carpeta.resolve()}')


if __name__ == '__main__':
    main()
