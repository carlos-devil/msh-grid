"""Small PyVista UI helpers shared between fem_class.py and fem_operations.py.

Pulled out into its own module (rather than defined once in fem_class.py and
duplicated verbatim inside fem_operations.py::exSurface) so the two call
sites can't drift out of sync with each other.
"""


class SetVisibilityCallback:
    """Helper callback to keep a reference to the actor being modified."""

    def __init__(self, actor):
        self.actor = actor

    def __call__(self, state):
        self.actor.SetVisibility(state)
