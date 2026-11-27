class DanzaEvalError(Exception):
    """Error esperado que la interfaz puede mostrar al profesor."""


class VideoInvalido(DanzaEvalError):
    pass


class CuerpoIncompleto(DanzaEvalError):
    pass


class ModeloNoEntrenado(DanzaEvalError):
    pass


class ReferenciaFaltante(DanzaEvalError):
    pass


class ComparacionInvalida(DanzaEvalError):
    pass
