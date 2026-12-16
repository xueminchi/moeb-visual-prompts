"""MTEB adapters for the two Jina controls and Gemma, Qwen and CLIP."""

from unittest.mock import patch

from . import retrieval as backend
from .retrieval import require


def jina_query(enc, data, batch, task, prefix):
    original = enc.model.encode
    adapter = enc.model[0].model
    calls = []

    def controlled(inputs, *args, **kw):
        require(kw["task"] == "retrieval" and kw["prompt"] == "Query: ", "unexpected native Jina query")
        kw.update(task=task, prompt=prefix)
        calls.append(len(inputs))
        return original(inputs, *args, **kw)

    with (
        patch.object(enc.model, "encode", controlled),
        patch.object(adapter, "set_adapter", wraps=adapter.set_adapter) as applied,
    ):
        arr = backend.native_encode(enc, data.meta, data.queries, "query", batch)
        require(sum(calls) == len(data.qids) and applied.call_count > 0, "missing query adapter")
        require(all(a.args[0] in ([task], task) for a in applied.call_args_list), "adapter drift")
    return arr


def documents(name, enc, data, db, plan, taskkey):
    if name == "nano":
        # Nano deliberately aliases BOTH modality tokens to <image>. Validate
        # only the present modality, then restore both aliases before expansion.
        proc = enc.model[0].processor
        require(proc.image_token == proc.video_token == "<image>", "unexpected nano placeholder")
        validate = proc.validate_inputs

        def check_single(**kw):
            video = plan["tasks"][taskkey]["modality"] == "text_to_video"
            require(
                (kw["images"] is None) == video and (kw["videos"] is not None) == video, "mixed inputs"
            )
            with patch.object(proc, "image_token" if video else "video_token", None):
                return validate(**kw)

        with patch.object(proc, "validate_inputs", check_single):
            gallery, frames = backend.encode_docs(enc, data, db)
    else:
        gallery, frames = backend.encode_docs(enc, data, db)
    return gallery, frames
