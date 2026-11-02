"""BI-Mam model clients and registry."""


def load_auto_vlm():
    """Return (AutoModelClass, AutoProcessor) for the installed transformers.

    The vision-language auto class was renamed in transformers 5.0; importing it
    lazily keeps the API importable on both 4.x and 5.x without a hard failure.
    """
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as model_cls
    except ImportError:
        from transformers import AutoModelForVision2Seq as model_cls
    return model_cls, AutoProcessor
