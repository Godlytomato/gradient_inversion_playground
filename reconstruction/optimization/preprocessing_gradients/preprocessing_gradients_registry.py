from reconstruction.optimization.post_update.implementations import morphological_denoise
from reconstruction.optimization.preprocessing_gradients.preprocessing_gradients_def import (
    preprocessing_gradients_def,
)

from reconstruction.optimization.preprocessing_gradients.implementations.none import (
    no_preprocessing,
)

preprocessing_gradients_registry = {

    "none": preprocessing_gradients_def(
        name="none",
        function=no_preprocessing,
        requires=set(),
    ),
    "morphological_denoise": preprocessing_gradients_def(
        name="morphological_denoise",
        function=morphological_denoise,
        requires=set(),
    ),
}