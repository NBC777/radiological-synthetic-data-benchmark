"""Compatibilidade matplotlib: Axes.boxplot(labels=...) foi renomeado para tick_labels=... (3.9)
e o nome antigo foi removido (3.11). bp_labels() devolve o kwarg correto para a versão instalada."""
import matplotlib


def bp_labels(labels):
    major, minor = (int(x) for x in matplotlib.__version__.split(".")[:2])
    return {"tick_labels": labels} if (major, minor) >= (3, 9) else {"labels": labels}
