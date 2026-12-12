"""Real-model protocol regression; sequential, no external Python dependencies.

Usage: python3 tests/test_runtime_cancellation.py build/helios_runtime model.hnf
"""
import json
import queue
import subprocess
import sys
import threading
import time


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def main():
    proc = subprocess.Popen(
        [sys.argv[1], "--model", sys.argv[2], "--ctx", "16384", "--temp", "0"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        # The protocol is UTF-8. Without this, Windows reads and writes the pipe in
        # the console code page (cp1252) and the template no longer measures what
        # ready announced.
        encoding="utf-8",
    )
    events = queue.Queue()

    def read():
        for line in proc.stdout:
            try:
                events.put(json.loads(line))
            except Exception as exc:
                events.put(exc)
        events.put(EOFError("runtime closed stdout"))

    threading.Thread(target=read, daemon=True).start()

    def receive(timeout=60):
        event = events.get(timeout=timeout)
        if isinstance(event, Exception):
            raise event
        print(json.dumps(event), flush=True)  # ASCII: any console can show it
        return event

    def send(value):
        proc.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def until(kind, rid=None, seconds=60):
        observed = []
        deadline = time.monotonic() + seconds
        while True:
            event = receive(max(.01, deadline-time.monotonic()))
            observed.append(event)
            if event["type"] == kind and (rid is None or event.get("request_id") == rid):
                return event, observed

    gen = {"temperature": 0, "max_visible_tokens": 16, "max_thinking_tokens": 0,
           "preformatted": True, "reuse_prefix": True, "close_turn": False,
           "prefill_progress": True}
    # The chat marks the engine announces in ready (from the HNF, or its family's).
    chat = {}

    def prompt(body):
        return chat["bos"] + chat["system"] + chat["user"] + body + chat["end"] + chat["model"]

    def follow_up(text, answer, body):
        return text + answer + chat["end"] + chat["user"] + body + chat["end"] + chat["model"]

    def turn(rid, body):
        send({"type": "turn", "request_id": rid,
              "messages": [{"role": "user", "content": prompt(body)}], "generation": gen})

    try:
        # Loading a big MoE with its experts pinned in RAM from a slow disk takes over a minute
        # (Qwen 3.6 35B on a lone 2080 Ti from a USB disk: 67 s); the CTest TIMEOUT still bounds it.
        ready, _ = until("ready", seconds=600)
        until("session_opened")
        # The Jinja template stored in the HNF reaches the client byte for byte,
        # so the adapter can format prompts without a separate file.
        announced = ready["model"]["chat_template_bytes"]
        # The tokens the template needs come from the HNF tokenizer, as text or null.
        for key in ("bos_token", "eos_token"):
            check(key in ready["model"], key + " missing from ready")
            check(ready["model"][key] is None or isinstance(ready["model"][key], str), key + " is not text")
        # The marks the model reasons between, or null when it does not reason.
        check("thinking" in ready["model"], "thinking missing from ready")
        thinking = ready["model"]["thinking"]
        check(thinking is None or (isinstance(thinking.get("close"), str) and thinking["close"]
                                   and (thinking.get("open") is None or isinstance(thinking["open"], str))),
              "thinking is neither null nor a pair of marks")
        # How the model writes tool calls, or null when its template cannot offer tools.
        check("tools" in ready["model"], "tools missing from ready")
        tools = ready["model"]["tools"]
        check(tools is None or (tools.get("syntax") in ("gemma4", "json", "qwen_xml")
                                and all(isinstance(tools["call"].get(k), str) and tools["call"][k]
                                        for k in ("open", "close"))
                                and (tools.get("response") is None
                                     or all(isinstance(tools["response"].get(k), str) for k in ("open", "close")))),
              "tools is neither null nor a syntax with its marks")
        send({"type": "chat_template", "request_id": "template"})
        if announced:
            template, _ = until("result", "template")
            check(len(template["chat_template"].encode("utf-8")) == announced, "template size differs from ready")
            check(template["model_state"]["cache_position"] == 0, "template request touched the KV")
        else:
            missing, _ = until("error", "template")
            check(missing["code"] == "no_chat_template", "missing template not reported")
        marks = ready["model"]["chat"]
        for key in ("turn_open", "turn_close", "assistant_role", "assistant_no_thinking"):
            check(isinstance(marks.get(key), str), "chat." + key + " missing from ready")
        check((marks["image"] is not None) == bool(ready["model"]["multimodal"] and
                                                   ready["model"]["vision_adapter"]),
              "chat.image does not match the vision announced")
        # A system turn at the start (Qwen4's reasoning effort), as the engine writes it.
        system = marks["system_no_thinking"]
        chat.update(bos=ready["model"]["bos_token"] or "",
                    user=marks["turn_open"] + "user\n", end=marks["turn_close"] + "\n",
                    model=marks["turn_open"] + marks["assistant_role"] + "\n" + marks["assistant_no_thinking"],
                    stop=marks["turn_close"], image=marks["image"],
                    system="" if system is None else marks["turn_open"] + "system\n" + system + marks["turn_close"] + "\n")
        gen["stop_tokens"] = [chat["stop"]]
        # Wrong targets must not cancel an unrelated active turn. After an
        # explicit rejection, another progress event proves work continued.
        body = "El servidor registra eventos de red, memoria, disco y conexiones activas.\n" * 384
        turn("long", body + "Explica el informe.")
        first, _ = until("prefill_progress", "long")
        send({"type": "cancel", "request_id": "wrong", "target": "different"})
        rejected, _ = until("error", "wrong")
        check(rejected["code"] == "not_active", "wrong cancellation not rejected")
        progress, _ = until("prefill_progress", "long")
        check(progress["processed_tokens"] > first["processed_tokens"], "wrong target stopped progress")
        sent_at = time.monotonic()
        send({"type": "cancel", "request_id": "cancel-long", "target": "long"})
        done, trace = until("completed", "long")
        check(done["finish_reason"] == "cancelled", "prefill cancellation failed")
        check(done["usage"]["prefill_tokens"] < progress["total_tokens"], "processed full cancelled input")
        check(done["usage"]["generated_tokens"] == 0 and done["visible_text"] == "", "cancel generated text")
        check(done["model_state"]["cache_position"] == 0, "cancel retained partial input")
        check(done["timings"]["first_token_ms"] == -1, "cancel reported first token")
        check(any(e.get("request_id") == "cancel-long" and e.get("ok") for e in trace), "cancel not acknowledged")
        print("CANCEL_ROUNDTRIP_MS", (time.monotonic()-sent_at)*1000, flush=True)

        short = "Explica en un párrafo cómo funciona una base de datos relacional."
        turn("first", short)
        first, trace = until("completed", "first")
        check(first["visible_text"], "missing visible text")
        kinds = [e["type"] for e in trace]
        check(kinds.index("prefill") < kinds.index("text_delta") < kinds.index("completed"), "event order")
        check(first["timings"]["first_token_ms"] >= 0, "missing first token timing")
        check("queue_ms" in first["timings"], "missing queue timing")
        # The card after the turn, so a client can tell when another program took VRAM.
        check(all(isinstance(first.get("vram", {}).get(key), int) and first["vram"][key] >= 0
                  for key in ("free_mib", "others_mib", "spilled_mib")), "vram missing from completed")
        check(first["model_state"]["cache_position"] ==
              first["usage"]["prefill_tokens"] + first["usage"]["generated_tokens"],
              "runtime ignored close_turn=false")
        turn("repeat", short)
        repeated, _ = until("completed", "repeat")
        check(repeated["visible_text"] == first["visible_text"], "repeat changed output")
        # Attention-only models rewind to the last prompt token; linear-attention ones
        # (Qwen) to the snapshot taken before the last stretch of the turn.
        usage = repeated["usage"]
        check(usage["prefill_reused"] > 0 and 1 <= usage["prefill_tokens"] <= 8 and
              usage["prefill_tokens"] + usage["prefill_reused"] == first["usage"]["prefill_tokens"],
              "runtime did not honor preformatted/reuse_prefix")
        # Sampling per turn: with one candidate a hot temperature picks what greedy
        # picks, and a top_k over the cap is clamped instead of breaking the turn.
        def sampled(rid, **options):
            send({"type": "turn", "request_id": rid, "messages": [{"role": "user", "content": prompt(short)}],
                  "generation": dict(gen, temperature=0.8, **options)})
            return until("completed", rid)[0]
        check(sampled("top-k-one", top_k=1)["visible_text"] == first["visible_text"],
              "top_k=1 did not pick the most likely tokens")
        check(sampled("top-p-tiny", top_p=0.000001)["visible_text"] == first["visible_text"],
              "a tiny top_p did not pick the most likely tokens")
        check(sampled("top-k-over", top_k=500, top_p=0.95, repetition_penalty=1.05)["visible_text"],
              "a top_k over the cap gave no text")
        turn("after-sampling", short)
        check(until("completed", "after-sampling")[0]["visible_text"] == first["visible_text"],
              "sampling options leaked into the next turn")
        gen["stop_tokens"] = ["<|not_a_real_stop_token_for_this_test|>"]
        turn("invalid-stop", short)
        invalid, _ = until("error", "invalid-stop")
        check(invalid["code"] == "invalid_stop_token", "runtime ignored stop_tokens")
        check(invalid["model_state"]["cache_position"] == repeated["model_state"]["cache_position"],
              "invalid stop token changed the cache")
        # An image already processed stays in the KV: a later turn resends the whole
        # prompt with its marker and no attachment, and nothing is processed again.
        if ready["model"]["multimodal"]:
            gen["stop_tokens"] = [chat["stop"]]
            send({"type": "reset", "request_id": "before-image"})
            until("result", "before-image")

            def image(rid, rgb):
                side = 224
                send({"type": "attachment", "request_id": rid, "kind": "rgb8",
                      "width": side, "height": side, "stride": side * 3, "bytes": side * side * 3})
                proc.stdin.flush()
                proc.stdin.buffer.write(bytes(rgb) * (side * side) + b"\n")
                proc.stdin.buffer.flush()
                until("result", rid)

            def image_turn(rid, text, attachments):
                send({"type": "turn", "request_id": rid, "attachment_ids": attachments,
                      "messages": [{"role": "user", "content": text}], "generation": gen})

            question = prompt(chat["image"] + "¿De qué color es esta imagen? Una sola palabra.")
            image("red", (255, 0, 0))
            image_turn("see", question, ["red"])
            seen, _ = until("completed", "see")
            check("roj" in seen["visible_text"].lower(), "the model did not see the image")
            with_image = seen["model_state"]["cache_position"]
            # A 224 px image is 256 vectors in Gemma 4 and 49 in Qwen; the text alone is ~25 tokens.
            check(with_image > 64, "the image did not take its place in the KV")

            follow = follow_up(question, seen["visible_text"], "Dilo otra vez, en mayúsculas.")
            image_turn("again", follow, [])
            again, _ = until("completed", "again")
            check(again["usage"]["prefill_reused"] >= with_image - 2, "the image was processed again")
            check("ROJ" in again["visible_text"], "the follow-up lost the image")

            # A second image: only the new one is processed.
            third = follow_up(follow, again["visible_text"], chat["image"] + "¿Y esta otra? Una sola palabra.")
            image("blue", (0, 0, 255))
            image_turn("second", third, ["blue"])
            second, _ = until("completed", "second")
            check("azul" in second["visible_text"].lower(), "the second image was not seen")
            check(second["usage"]["prefill_reused"] >= again["model_state"]["cache_position"] - 2,
                  "the second image made the engine process the first again")

            # Without preformatting the engine writes the image mark of this model itself.
            send({"type": "reset", "request_id": "before-plain"})
            until("result", "before-plain")
            image("plain-red", (255, 0, 0))
            send({"type": "turn", "request_id": "plain", "attachment_ids": ["plain-red"],
                  "messages": [{"role": "user", "content": "¿De qué color es esta imagen? Una sola palabra."}],
                  "generation": dict(gen, preformatted=False, reuse_prefix=False)})
            plain, _ = until("completed", "plain")
            check("roj" in plain["visible_text"].lower(), "the engine's own format lost the image")

            # With an empty KV the images of the prompt are gone: it says so.
            send({"type": "reset", "request_id": "after-image"})
            until("result", "after-image")
            image_turn("lost", follow, [])
            lost, _ = until("error", "lost")
            check(lost["code"] == "image_marker_mismatch", "a marker without its image went through")
            check(lost["model_state"]["cache_position"] == 0, "the rejected turn touched the KV")
        send({"type": "shutdown", "request_id": "end"})
        until("result", "end")
        check(proc.wait(timeout=10) == 0, "runtime failed on shutdown")
        print("PASS runtime: targeted cancel, chunk progress, streaming order, timings, prefix reuse and images kept in the KV")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
