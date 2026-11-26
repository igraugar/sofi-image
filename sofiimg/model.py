"""One prediction contract for every image classifier.

SOFI queries a black box thousands of times and needs nothing from it beyond
class probabilities. The wrapper below reduces any supported estimator to a
single function that receives an array shaped ``(n_instances, height, width,
n_channels)`` and returns an array shaped ``(n_instances, n_classes)`` whose
rows sum to one.

Four families are recognized without importing their libraries at module load,
so neither PyTorch nor TensorFlow becomes a dependency of the package.

1. A scikit-learn style estimator exposing ``predict_proba``, including the
   pipelines that flatten an image into a feature vector.
2. A Keras or TensorFlow model, evaluated through its call interface.
3. A ``torch.nn.Module``, evaluated under ``no_grad`` on the device of its own
   parameters. Convolutional networks, the architectures of ``timm`` and the
   image models of ``transformers`` all arrive through this branch.
4. Anything else that is callable, or whose output method is named through
   ``output_fn``.

A fitted model is always required, since the explanation describes that model
and nothing else. What ``output_fn`` adds is a way of naming the method of the
model that produces the outputs, for the cases where the detection would pick
the wrong one or where no method is exposed under a familiar name.

Two conventions are resolved once, on a probe batch drawn from the training
data, and then held fixed. The output convention states whether the model emits
probabilities or logits, and the channel layout states whether it expects the
channel axis before the two spatial axes, as PyTorch does, or after them, as
Keras does. The output convention is detected on the probe, the layout follows
the framework of the model, and both can be stated explicitly.

A model that exposes hard labels alone is rejected at construction time.
Probability degradation is the quantity SOFI measures, so a label is not enough,
and failing early with a readable message is preferable to failing inside the
search.
"""

from __future__ import annotations

import sys
import warnings
from typing import List, Optional, Sequence

import numpy as np

__all__ = ["ClassifierWrapper"]

_TOLERANCE = 1e-3


def _class_lineage(obj) -> List[str]:
    """Fully qualified names of the classes an object inherits from."""
    return [f"{cls.__module__}.{cls.__name__}" for cls in type(obj).__mro__]


def _looks_like_torch(model) -> bool:
    return any(name.startswith("torch.nn.modules") for name in _class_lineage(model))


def _looks_like_keras(model) -> bool:
    lineage = _class_lineage(model)
    return any(
        name.startswith("keras.") or name.startswith("tensorflow.")
        for name in lineage
    )


def _to_numpy(output) -> np.ndarray:
    """Convert whatever a framework returned into a float array.

    The image models of ``transformers`` return a dataclass rather than a
    tensor, and the field holding the class scores is named ``logits``, so it is
    unwrapped here rather than in every caller. A mapping is treated the same
    way, since a traced or exported model often returns one.
    """
    for attribute in ("logits", "prediction_logits"):
        if hasattr(output, attribute):
            output = getattr(output, attribute)
            break
    else:
        if isinstance(output, dict):
            for key in ("logits", "probabilities", "predictions", "output"):
                if key in output:
                    output = output[key]
                    break
    if isinstance(output, (list, tuple)):
        # a single output is unambiguous, while several outputs leave the class
        # scores unidentified, and guessing the first one would be silent
        if len(output) != 1:
            raise ValueError(
                f"The model returned {len(output)} outputs, so the one holding the "
                "class scores cannot be identified. Pass output_fn, a callable "
                "that receives a batch and returns the class scores alone."
            )
        output = output[0]
    if hasattr(output, "detach"):
        # a PyTorch tensor, moved to the host whatever device holds it
        output = output.detach().cpu()
    if hasattr(output, "numpy"):
        output = output.numpy()
    return np.asarray(output, dtype=float)


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _is_probability(matrix: np.ndarray) -> bool:
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        return False
    if np.any(matrix < -_TOLERANCE) or np.any(matrix > 1.0 + _TOLERANCE):
        return False
    return bool(np.allclose(matrix.sum(axis=1), 1.0, atol=1e-2))


class ClassifierWrapper:
    """Uniform probability interface over an image classifier.

    Parameters
    ----------
    model : object
        Fitted classifier. PyTorch modules, including those of ``timm`` and of
        ``transformers``, Keras models and scikit-learn style estimators are
        recognized without further declaration.
    output_fn : str or callable, optional
        Method of the model that produces the outputs. A string names an
        attribute of the model, such as ``"predict_proba"`` or ``"forward"``,
        and a callable receives the batch and returns the outputs directly. The
        detection resolves it when the argument is left out, which covers the
        supported families.
    output : {"auto", "proba", "logits"}, default="auto"
        Whether the raw output already holds probabilities. Under ``auto`` the
        probe decides, and a softmax is applied only when the raw output fails
        the simplex test. Stating the convention removes any doubt.
    channels_first : {"auto", True, False}, default="auto"
        Whether the model expects the channel axis before the two spatial axes,
        which is the PyTorch convention, or after them, which is the Keras
        convention. Under ``auto`` the convention of the framework is used,
        channels first for a PyTorch module and channels last for every other
        model, with no second attempt, so a model that departs from its
        framework must state the layout.
    classes : sequence, optional
        Class labels in the order of the probability columns, used for
        reporting alone. They are read from the estimator when available.
    device : str, optional
        Device on which a PyTorch module is evaluated. The device of the
        parameters of the module is used by default.
    batch_size : int, optional
        Largest number of images sent to the model in one call. A cumulative
        marginalization curve of many segments, multiplied by the replicas,
        produces batches an image model cannot always hold, so splitting them
        keeps the memory bounded. The whole batch goes at once by default.
    verbose : bool, default=False
        Whether the resolved conventions are announced once at construction.

    Attributes
    ----------
    n_classes : int
        Number of probability columns, read from the probe.
    backend : str
        Name of the family that was detected.
    """

    def __init__(
        self,
        model,
        output_fn=None,
        output: str = "auto",
        channels_first="auto",
        classes: Optional[Sequence] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
        verbose: bool = False,
    ):
        if model is None:
            raise TypeError(
                "A fitted model is required, since the explanation describes "
                "that model. Pass the estimator itself, and use output_fn to "
                "name the method that produces its outputs when the automatic "
                "detection would pick the wrong one."
            )
        if output not in ("auto", "proba", "logits"):
            raise ValueError("output must be 'auto', 'proba' or 'logits'.")
        if channels_first not in ("auto", True, False):
            raise ValueError("channels_first must be 'auto', True or False.")
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError("batch_size must be a positive integer or None.")

        self.model = model
        self.device = device
        self.batch_size = None if batch_size is None else int(batch_size)
        self._output_fn = output_fn
        self._output = output
        self._channels_first = channels_first
        self.verbose = bool(verbose)

        self.backend, self._raw = self._resolve_backend()
        self.classes = list(classes) if classes is not None else self._read_classes()
        self.n_classes: Optional[int] = None
        self.input_form_: Optional[str] = None
        self.n_calls_ = 0

    # ----------------------------------------------------------- resolution
    def _resolve_backend(self):
        if self._output_fn is not None and not isinstance(self._output_fn, str):
            if not callable(self._output_fn):
                raise TypeError(
                    "output_fn must be the name of a method of the model or a "
                    "callable receiving a batch."
                )
            # a callable takes full responsibility for the conversion, so it is
            # handed the batch exactly as the explainer holds it
            return "declared", lambda batch: self._output_fn(batch)
        if self._output_fn is not None:
            method = getattr(self.model, self._output_fn, None)
            if not callable(method):
                raise TypeError(
                    f"The model exposes no callable attribute named "
                    f"'{self._output_fn}'."
                )
            # a model of a recognized family keeps that family, so the declared
            # method still receives the input in the form its framework expects.
            # Anything else is called with the batch as the explainer holds it
            if not (
                hasattr(self.model, "predict_proba")
                or _looks_like_keras(self.model)
                or _looks_like_torch(self.model)
            ):
                return f"declared:{self._output_fn}", lambda batch: method(batch)
        if hasattr(self.model, "predict_proba"):
            return "sklearn", self._raw_sklearn
        # Keras is tested before PyTorch on purpose. Under the torch backend a
        # Keras model inherits from torch.nn.Module, so the reverse order would
        # route it into the torch branch and bypass its own call convention.
        if _looks_like_keras(self.model):
            return "keras", self._raw_keras
        if _looks_like_torch(self.model):
            return "torch", self._raw_torch
        if callable(self.model):
            return "callable", lambda batch: self.model(batch)
        raise TypeError(
            "The model exposes neither predict_proba nor a call interface, so "
            "SOFI cannot obtain class probabilities from it. Name the method "
            "that produces them through output_fn."
        )

    def _read_classes(self):
        for attribute in ("classes_", "classes"):
            values = getattr(self.model, attribute, None)
            # an attribute that is not a sequence, such as a count of classes,
            # does not name the classes, so it is not read as their names
            if values is not None and not isinstance(values, (str, bytes)) and hasattr(values, "__iter__"):
                return list(values)
        # the image models of transformers carry their labels in the config
        config = getattr(self.model, "config", None)
        mapping = getattr(config, "id2label", None)
        if isinstance(mapping, dict) and mapping:
            return [mapping[key] for key in sorted(mapping)]
        return None

    def calibrate(self, probe: np.ndarray) -> "ClassifierWrapper":
        """Fix the output convention and the channel layout on a probe batch.

        Parameters
        ----------
        probe : array
            A few images shaped ``(n, height, width, n_channels)``, normally
            drawn from the training data.

        Returns
        -------
        ClassifierWrapper
            The wrapper itself, so the call chains.
        """
        probe = np.asarray(probe, dtype=float)
        if probe.ndim == 3:
            probe = probe[..., None]
        if probe.ndim != 4:
            raise ValueError(
                "The probe must be shaped (n_instances, height, width, "
                "n_channels)."
            )
        if len(probe) == 0:
            raise ValueError(
                "The probe batch is empty, so the conventions of the model "
                "cannot be resolved. Pass training data that holds at least one "
                "instance."
            )
        if not np.all(np.isfinite(probe)):
            raise ValueError(
                "The probe batch holds values that are not finite. SOFI cannot "
                "resolve the conventions of a model on such input, and the "
                "marginalization statistics would be undefined as well."
            )
        probe = probe[: min(2, len(probe))]

        # "auto" means the convention of the framework, never a second attempt.
        # Only PyTorch expects the channel axis before the spatial ones, and
        # every other family receives the batch as the explainer holds it,
        # channels last. A model that departs from its framework must say so
        # through channels_first, since an estimator that flattens its input
        # accepts either layout and a retry could read the pixels of a color
        # image in the wrong order without any error
        if self._channels_first == "auto":
            layout = self.backend == "torch"
        else:
            layout = bool(self._channels_first)
        if self.backend == "sklearn":
            self._resolve_input_form(probe, layout)
        try:
            raw = _to_numpy(self._raw(self._orient(probe, layout)))
        except Exception as error:
            raise ValueError(
                f"The model rejected the probe batch laid out with "
                f"channels_first={layout}, with {type(error).__name__}, {error}. "
                "State channels_first if the model expects the other layout, or "
                "name the method that produces the scores through output_fn."
            ) from error
        if raw.ndim == 1:
            raw = raw.reshape(len(probe), -1)
        if raw.ndim != 2 or raw.shape[0] != len(probe):
            raise ValueError(
                f"The model returned an output shaped {raw.shape} for a probe of "
                f"{len(probe)} images, where a matrix of class scores, one row per "
                "image, was expected. Name the method that produces the scores "
                "through output_fn."
            )
        if raw.shape[1] < 2:
            raise ValueError(
                "The model returned a single column of scores, so no "
                "alternative class exists and the probability of the "
                "predicted class can never fall. SOFI needs a classifier "
                "with at least two classes. A binary network ending in one "
                "sigmoid unit qualifies once its output is turned into two "
                "columns, which output_fn can do."
            )
        self._channels_first = layout
        self.n_classes = int(raw.shape[1])

        if self._output == "auto":
            self._output = "proba" if _is_probability(raw) else "logits"
            if self._output == "logits" and self.verbose:
                warnings.warn(
                    "The raw output of the model does not lie on the probability "
                    "simplex, so a softmax is applied to every query. Set "
                    "output='proba' if the model already returns probabilities.",
                    stacklevel=2,
                )
        elif self._output == "proba" and not _is_probability(raw):
            raise ValueError(
                "output='proba' was requested and the probe output is not a "
                "matrix of probabilities, since its rows do not lie on the "
                "simplex. Declare output='logits', or leave output='auto'."
            )

        if self.classes is None:
            self.classes = list(range(self.n_classes))
        elif len(self.classes) != self.n_classes:
            raise ValueError(
                f"{len(self.classes)} class labels were declared while the model "
                f"returns {self.n_classes} columns of scores. The labels name the "
                "columns, and the training labels are mapped onto them, so both "
                "counts must agree."
            )
        if self.verbose:
            form = "" if self.input_form_ is None else f", input={self.input_form_}"
            print(
                f"[sofiimg] backend {self.backend}, {self.n_classes} classes, "
                f"channels_first={self._channels_first}, output={self._output}{form}"
            )
        return self

    # ------------------------------------------------------------- backends
    @staticmethod
    def _orient(batch: np.ndarray, channels_first: bool) -> np.ndarray:
        return np.transpose(batch, (0, 3, 1, 2)) if channels_first else batch

    def _method(self, default_name: str):
        """The method of the model that produces the outputs.

        The declared name wins when one was given, which is what lets a user
        select ``forward`` over ``__call__`` or an estimator method that the
        detection would not have picked, while the conversion of the input stays
        the one its framework expects.
        """
        name = self._output_fn or default_name
        return getattr(self.model, name)

    def _resolve_input_form(self, probe: np.ndarray, layout: bool) -> None:
        """Decide once whether the estimator reads images or flattened rows.

        An ordinary estimator reads one row per image, while a pipeline may
        hold a step that reads images. The images are offered first, and the
        rows only when the images are refused. The outcome is fixed for every
        later query, so no call ever retries in another form, and it is
        announced when verbose is set.
        """
        method = self._method("predict_proba")
        batch = self._orient(probe, layout)
        try:
            method(batch)
            self.input_form_ = "images"
            return
        except Exception as image_error:
            try:
                method(batch.reshape(len(batch), -1))
            except Exception as row_error:
                raise ValueError(
                    "The estimator rejected the probe both as images, with "
                    f"{type(image_error).__name__}, {image_error}, and as "
                    f"flattened rows, with {type(row_error).__name__}, "
                    f"{row_error}."
                ) from row_error
            self.input_form_ = "rows"

    def _raw_sklearn(self, batch: np.ndarray):
        method = self._method("predict_proba")
        if self.input_form_ == "rows":
            return method(batch.reshape(len(batch), -1))
        return method(batch)

    def _raw_torch(self, batch: np.ndarray):
        import torch

        device = self.device
        if device is None:
            try:
                device = next(self.model.parameters()).device
            except (StopIteration, AttributeError):  # pragma: no cover
                device = "cpu"
        tensor = torch.as_tensor(batch, dtype=torch.float32).to(device)
        was_training = getattr(self.model, "training", False)
        if was_training:
            self.model.eval()
        method = self._method("__call__") if self._output_fn else self.model
        with torch.no_grad():
            output = method(tensor)
        if was_training:  # pragma: no cover - restores the original mode
            self.model.train()
        return output

    def _raw_keras(self, batch: np.ndarray):
        # the call interface is far cheaper than predict on the small batches
        # SOFI issues, and no gradient is ever needed
        import contextlib

        guard = contextlib.nullcontext()
        torch_module = sys.modules.get("torch")
        if torch_module is not None:
            guard = torch_module.no_grad()
        if self._output_fn:
            method = self._method("__call__")
            with guard:
                return method(batch)
        with guard:
            return self.model(batch, training=False)

    # ---------------------------------------------------------- predictions
    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities of a batch of images.

        Parameters
        ----------
        X : array
            Images shaped ``(n, height, width, n_channels)``. A three
            dimensional array is read as a batch of single channel images.

        Returns
        -------
        ndarray
            Matrix shaped ``(n, n_classes)``.
        """
        batch = np.asarray(X, dtype=float)
        if batch.ndim == 3:
            batch = batch[..., None]
        if batch.ndim != 4:
            raise ValueError(
                "predict_proba expects an array shaped (n_instances, height, "
                f"width, n_channels), and the array received has shape "
                f"{batch.shape}."
            )
        if self.n_classes is None:
            self.calibrate(batch)
        if len(batch) == 0:
            return np.empty((0, self.n_classes), dtype=float)

        size = self.batch_size or len(batch)
        chunks = []
        for start in range(0, len(batch), size):
            piece = batch[start : start + size]
            raw = _to_numpy(self._raw(self._orient(piece, self._channels_first)))
            if raw.ndim == 1:
                raw = raw.reshape(len(piece), -1)
            self.n_calls_ += 1
            chunks.append(raw)
        raw = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        if not np.all(np.isfinite(raw)):
            raise ValueError(
                "The model returned scores that are not finite, so no curve built "
                "on them would mean anything. Check the input and the model."
            )
        if self._output == "logits":
            raw = _softmax(raw)
        return raw

    def predict(self, X) -> np.ndarray:
        """Position of the most probable class for every image.

        Parameters
        ----------
        X : array
            Images shaped ``(n, height, width, n_channels)``, or a three
            dimensional array read as a batch of single channel images.

        Returns
        -------
        ndarray
            Column position of the most probable class of each image.
        """
        return np.argmax(self.predict_proba(X), axis=1)

    def label_positions(self, labels) -> np.ndarray:
        """Column of the probability matrix that each label names.

        A label may name a class, compared as text so that ``1`` and ``"1"``
        agree, or it may be the integer position of a column, which is how
        labels encoded as ``0`` to ``n_classes - 1`` are read. The two readings
        are never mixed. When every label names a class the first one applies,
        when every label is an integer position the second one applies, and
        when both apply and disagree, as with classes ``[1, 0]``, the labels are
        ambiguous and refused. A label matching neither reading is refused as
        well, since a wrong column would silently direct an operator, or a
        comparison, toward the wrong class.

        Parameters
        ----------
        labels : array
            Labels as they appear in the data.

        Returns
        -------
        ndarray
            One column position per label.
        """
        if self.classes is None or self.n_classes is None:
            raise ValueError(
                "The classes of the model are not known yet. Calibrate the "
                "wrapper before mapping labels."
            )
        values = np.asarray(labels).ravel()
        lookup = {str(value): position for position, value in enumerate(self.classes)}
        by_name = (
            np.array([lookup[str(value)] for value in values], dtype=int)
            if all(str(value) in lookup for value in values)
            else None
        )
        by_position = None
        if values.dtype.kind in "iu" or (
            values.dtype.kind == "f" and np.all(np.isfinite(values)) and np.all(values == np.round(values))
        ):
            codes = values.astype(int)
            if np.all((codes >= 0) & (codes < self.n_classes)):
                by_position = codes
        if by_name is not None and by_position is not None and not np.array_equal(by_name, by_position):
            raise ValueError(
                f"The labels are ambiguous. They name the classes {list(self.classes)} "
                "and are also valid column positions, and the two readings "
                "disagree. Pass the labels as class names that are not integers, "
                "or reorder classes so that each class sits at the position its "
                "integer names."
            )
        if by_name is not None:
            return by_name
        if by_position is not None:
            return by_position
        unknown = sorted({str(value) for value in values} - set(lookup))
        raise ValueError(
            f"The labels {unknown[:5]} name no class of the model, whose columns "
            f"are {list(self.classes)}, and they are not integer positions from 0 "
            f"to {self.n_classes - 1} either. Pass labels as class names or as "
            "column positions."
        )

    def class_name(self, position: int) -> str:
        """Readable label of a class position, for the report and the figures.

        Parameters
        ----------
        position : int
            Column of the probability matrix.

        Returns
        -------
        str
            The declared label, or the position itself when none is known.
        """
        if self.classes is None or position >= len(self.classes):
            return str(position)
        return str(self.classes[position])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ClassifierWrapper(backend={self.backend}, n_classes={self.n_classes}, "
            f"output={self._output}, channels_first={self._channels_first})"
        )
