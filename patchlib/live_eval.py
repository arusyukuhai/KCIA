"""Local, disk-free inference on the trainer's existing model.

An inherited anonymous socketpair connects only the GUI and its own child.
No listening socket, checkpoint export, second model, or external peer request.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import threading
import time
from dataclasses import dataclass, field

MAX_FRAME = 128 * 1024
QUEUE_TIMEOUT = 180.0


def generation_timeout():
    """Bound the training pause; invalid overrides use the safe default."""
    try:
        value = float(os.environ.get('KCIA_LIVE_EVAL_SECONDS', '180'))
        return max(10.0, min(600.0, value)) if math.isfinite(value) else 180.0
    except ValueError:
        return 180.0


def encode(message):
    frame = json.dumps(message, ensure_ascii=False, allow_nan=False).encode('utf-8') + b'\n'
    if len(frame) > MAX_FRAME:
        raise ValueError('live EVAL message too large')
    return frame


def decode(frame):
    if not frame or len(frame) > MAX_FRAME or not frame.endswith(b'\n'):
        raise ValueError('invalid live EVAL frame')
    value = json.loads(frame)
    if not isinstance(value, dict):
        raise ValueError('invalid live EVAL message')
    return value


class LiveEvalClient:
    """One outstanding request; GUI polling and submission never block on the child."""
    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.running = False
        self.result = None
        self.closed = False
        self.cancel_requested = False
        self.sent = False
        self.request_id = 0
        self.started = None
        self.phase = None
        self.generated_tokens = 0

    def submit(self, options):
        with self.lock:
            if self.closed:
                raise RuntimeError('Live EVAL channel closed; restart trainer')
            if self.running:
                raise RuntimeError('An inference job is already running')
            self.request_id += 1
            ident = self.request_id
            frame = encode({'op': 'evaluate', 'id': ident, 'options': options})
            self.running = True
            self.started = time.monotonic()
            self.phase = "queued"
            self.generated_tokens = 0
            self.result = None
            self.cancel_requested = False
            self.sent = False
            threading.Thread(target=self._exchange, args=(ident, frame), daemon=True).start()

    def _send(self, frame):
        with self.send_lock:
            self.sock.sendall(frame)

    def _exchange(self, ident, frame):
        try:
            self._send(frame)
            with self.lock:
                self.sent = True
                cancel = self.cancel_requested
            if cancel:
                self._send(encode({'op': 'cancel', 'id': ident}))
            with self.sock.makefile('rb') as reader:
                while True:
                    response = decode(reader.readline(MAX_FRAME + 1))
                    if response.get('id') != ident:
                        raise ValueError('wrong live EVAL response')
                    if isinstance(response.get('result'), dict):
                        result = response['result']
                        break
                    phase = response.get('phase')
                    if phase not in ('running', 'generating'):
                        raise ValueError('wrong live EVAL progress')
                    with self.lock:
                        self.phase = phase
                        self.generated_tokens = int(response.get('tokens', 0))
        except (OSError, ValueError):
            result = {'error': 'Live EVAL trainer disconnected before returning a result'}
            with self.lock:
                self.closed = True
        with self.lock:
            if self.cancel_requested:
                result = {'error': 'Live EVAL cancelled'}
            self.result = result
            self.running = False
            self.phase = "done"

    def status(self):
        with self.lock:
            return {'running': self.running, 'done': self.result is not None,
                    'exit_code': None if self.running or self.result is None else int('error' in self.result),
                    'result': self.result, 'logs': '', 'live': True,
                    'phase': 'cancelling' if self.running and self.cancel_requested else self.phase,
                    'generated_tokens': self.generated_tokens,
                    'elapsed_seconds': int(time.monotonic() - self.started) if self.running and self.started is not None else 0}

    def _send_cancel(self, ident):
        try:
            self._send(encode({'op': 'cancel', 'id': ident}))
        except OSError:
            pass

    def cancel(self):
        with self.lock:
            if self.running and not self.cancel_requested:
                self.cancel_requested = True
                if self.sent:
                    threading.Thread(target=self._send_cancel, args=(self.request_id,), daemon=True).start()

    def close(self):
        with self.lock:
            self.closed = True
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()


@dataclass
class Request:
    options: dict
    ident: int = 0
    cancelled: threading.Event = field(default_factory=threading.Event)
    in_progress: bool = False
    timer: threading.Timer | None = None
    progress: object = None


class LiveEvalService:
    """Only the main trainer loop may execute a queued request.

    The IPC reader is independent of asyncio so an in-process certified
    bootstrap retry can keep the same private channel and pending request.
    """
    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        self.request = None
        self.send_lock = threading.Lock()
        self.closed = False
        self.tokenizer = None
        self.tokenizer_key = None
        threading.Thread(target=self._read, name='kcia-live-eval-ipc', daemon=True).start()

    @classmethod
    def from_environment(cls, args):
        existing = getattr(args, '_live_eval_service', None)
        if existing is not None:
            return existing
        fd = os.environ.pop('KCIA_LIVE_EVAL_FD', None)
        if fd is None:
            return None
        service = cls(socket.socket(fileno=int(fd)))
        args._live_eval_service = service
        return service

    def _read(self):
        try:
            with self.sock.makefile('rb') as reader:
                while True:
                    frame = reader.readline(MAX_FRAME + 1)
                    if not frame:
                        break
                    message = decode(frame)
                    ident = message.get('id')
                    if type(ident) is not int or ident <= 0:
                        raise ValueError('invalid live EVAL id')
                    if message.get('op') == 'cancel':
                        self._end_queued(ident, 'Live EVAL cancelled', cancel=True)
                        continue
                    with self.lock:
                        if message.get('op') != 'evaluate' or self.request is not None:
                            raise ValueError('invalid or overlapping live EVAL request')
                        options = message.get('options')
                        if not isinstance(options, dict):
                            raise ValueError('invalid live EVAL options')
                        request = Request(options, ident)
                        request.timer = threading.Timer(QUEUE_TIMEOUT, self._end_queued,
                            args=(ident, 'Live EVAL waited 180s for a safe training boundary; retry or check TRAINING logs'))
                        request.timer.daemon = True
                        self.request = request
                        request.timer.start()
        except (OSError, ValueError):
            pass
        finally:
            self.close()

    def _send(self, message):
        try:
            with self.send_lock:
                self.sock.sendall(encode(message))
        except (OSError, ValueError):
            self.close()

    def _end_queued(self, ident, error, *, cancel=False):
        """Finish a request without touching the resident model."""
        with self.lock:
            request = self.request
            if self.closed or request is None or request.ident != ident:
                return
            if cancel:
                request.cancelled.set()
            if request.in_progress:
                return  # never release model barriers during a GPU operation
            self.request = None
            if request.timer is not None:
                request.timer.cancel()
        self._send({'id': ident, 'result': {'error': error}})

    async def serve_pending(self, evaluate):
        with self.lock:
            request = self.request
            if self.closed or request is None or request.in_progress:
                return False
            request.in_progress = True
            if request.timer is not None:
                request.timer.cancel()
        request.progress = lambda tokens: self._send({'id': request.ident, 'phase': 'generating', 'tokens': tokens})
        try:
            await asyncio.to_thread(self._send, {'id': request.ident, 'phase': 'running'})
            if request.cancelled.is_set():
                raise RuntimeError('Live EVAL cancelled')
            result = await evaluate(request)
            if request.cancelled.is_set():
                raise RuntimeError('Live EVAL cancelled')
        except Exception as exc:
            result = {'error': type(exc).__name__ + ': ' + str(exc)[:1200],
                      'hint': 'Live EVAL uses the resident training device and precision. Reduce input/output tokens if memory is low.'}
        finally:
            with self.lock:
                self.request = None
        await asyncio.to_thread(self._send, {'id': request.ident, 'result': result})
        return True

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.request is not None:
                self.request.cancelled.set()
                if self.request.timer is not None:
                    self.request.timer.cancel()
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()

    def evaluate(self, request, model, adapter, manifest, *, device, context, metadata):
        from .model_design import tokenizer_identity
        from .hf_load_v85 import load_hf_tokenizer
        key = tokenizer_identity(manifest)
        if self.tokenizer_key != key:
            # Never download or write tokenizer assets during live EVAL.
            self.tokenizer = load_hf_tokenizer(key[0], revision=key[1],
                                                trust_remote_code=False, local_files_only=True)
            self.tokenizer_key = key
        return evaluate_resident(model, adapter, self.tokenizer, manifest, request,
                                 device=device, context=context, metadata=metadata)


def evaluate_resident(model, adapter, tokenizer, manifest, request, *, device, context, metadata):
    """Forward only. No optimizer, seal, tensor export, model clone or dtype move."""
    import torch
    from .eval_chat import render_chat_prompt, eos_ids, stop_sequences, matched_suffix, trim_completion
    from .kcia_eval_worker import _context_window
    from .model_loading_v110 import input_device

    options = request.options
    prompt = options.get('prompt', '')
    tokens = options.get('max_tokens', 128)
    if not isinstance(prompt, str) or len(prompt) > 8000 or type(tokens) is not int or not 1 <= tokens <= 512:
        raise ValueError('invalid live EVAL prompt or token budget')
    if options.get('precision', 'auto') != 'auto':
        raise ValueError('Live EVAL requires AUTO precision (resident model)')
    task = manifest['model']['architecture']
    if task not in ('causal-lm', 'seq2seq-lm', 'masked-lm', 'sequence-classification'):
        raise ValueError('unsupported resident model task')
    generative = task in ('causal-lm', 'seq2seq-lm')
    chat_native = None
    if 'messages' in options:
        if not generative:
            raise ValueError('chat requires a generative model')
        prompt, chat_native = render_chat_prompt(tokenizer, options['messages'])
    # Never reserve more context than the currently safe training window.
    prompt_budget, output_budget = _context_window(model, tokenizer, tokens if generative else 0)
    total = min(prompt_budget + output_budget, max(2, int(context)))
    output_budget = min(output_budget, max(1, total // 2)) if generative else 0
    prompt_budget = max(1, total - output_budget)
    old_side = tokenizer.truncation_side
    if chat_native is not None:
        tokenizer.truncation_side = 'left'
    try:
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=prompt_budget, **({'add_special_tokens':False} if chat_native else {}))
    finally:
        tokenizer.truncation_side = old_side
    if inputs['input_ids'].shape[-1] == 0:
        starter = tokenizer.bos_token_id
        if starter is None:
            starter = tokenizer.eos_token_id
        if starter is None:
            raise ValueError('empty input and no BOS/EOS token')
        inputs = {'input_ids': torch.tensor([[starter]]), 'attention_mask': torch.ones((1, 1), dtype=torch.long)}
    budget = generation_timeout()
    deadline = time.monotonic() + budget
    timed_out = False
    cache_used = False
    cache_reason = "not_generative"
    cache_estimate = None
    cache_retried = False
    last_logit_only = False

    def check_cancel():
        if request.cancelled.is_set():
            raise RuntimeError('Live EVAL cancelled')

    with adapter.lock:
        check_cancel()
        target = input_device(model, device)
        modes = [(module, module.training) for module in model.modules()]
        # Do NOT use inference_mode: lazy LoHA caches created there can become
        # inference tensors that cannot be saved for backward on the next step.
        try:
            model.eval()
            with torch.no_grad():
                inputs = {k: v.to(target) for k, v in inputs.items()}
                if generative:
                    from transformers import StoppingCriteria, StoppingCriteriaList

                    sequences = stop_sequences(tokenizer, chat_native)
                    max_suffix=max(map(len,sequences),default=0)
                    boundaries = eos_ids(tokenizer,model,chat=bool(chat_native)) if chat_native is not None else []
                    initial = inputs['input_ids'].shape[-1] if task == 'causal-lm' else 1

                    class Stop(StoppingCriteria):
                        last_report = 0.0

                        def __call__(self, input_ids, scores, **kwargs):
                            now = time.monotonic()
                            if request.progress is not None and now - self.last_report >= 2.0:
                                request.progress(max(0, int(input_ids.shape[-1]) - initial))
                                self.last_report = now
                            ended = bool(sequences and matched_suffix(input_ids[0,max(initial,input_ids.shape[-1]-max_suffix):].tolist(),sequences))
                            return request.cancelled.is_set() or now >= deadline or ended

                    pad = tokenizer.pad_token_id
                    if pad is None:
                        pad = tokenizer.eos_token_id
                    if pad is None:
                        pad = getattr(model.config, 'pad_token_id', None)
                    if pad is None:
                        raise ValueError('no pad/eos token for generation')
                    from .live_eval_cache import (advertises_cache, cache_policy, last_logit_options,
                        recoverable_cache_error, release_allocator_cache)
                    cache_used, cache_reason, cache_estimate = cache_policy(
                        model, target, task, int(inputs['input_ids'].shape[-1]), output_budget)

                    logit_options = last_logit_options(model, task)
                    last_logit_only = bool(logit_options)

                    def generate(use_cache):
                        # Explicitly override the training config for this call only.
                        cache = {'use_cache': use_cache} if advertises_cache(model) else {}
                        return model.generate(**inputs, max_new_tokens=output_budget, do_sample=False,
                            pad_token_id=pad, stopping_criteria=StoppingCriteriaList([Stop()]), **({'eos_token_id':boundaries} if boundaries else {}), **cache, **logit_options)

                    try:
                        generated = generate(cache_used)
                    except Exception as exc:
                        if not cache_used or not recoverable_cache_error(exc):
                            raise
                        # Do not retain the exception/traceback, which can keep failed
                        # KV tensors alive. Retry outside the exception handler.
                        cache_retried = True
                    if cache_retried:
                        check_cancel()
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Cached generation failed before the time budget expired; retry with a shorter prompt')
                        release_allocator_cache(target)
                        cache_used, cache_reason = False, 'retry_without_cache'
                        if request.progress is not None:
                            request.progress(0)
                        generated = generate(False)
                    ids = generated[0][inputs['input_ids'].shape[-1]:] if task == 'causal-lm' else generated[0]
                    count = int(ids.numel())
                    # Keep raw generated count for timeout accounting.
                    if chat_native is not None:
                        ids = trim_completion(ids,sequences,boundaries)
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    timed_out = time.monotonic() >= deadline and count < output_budget
                    if timed_out and not count:
                        raise TimeoutError('No tokens generated within the live EVAL budget; reduce prompt length')
                elif task == 'sequence-classification':
                    probs = model(**inputs).logits[0].float().softmax(-1)
                    index = int(probs.argmax().item())
                    label = getattr(model.config, 'id2label', {}).get(index, str(index))
                    text, count = f'{label} ({float(probs[index].item()):.2%})', 0
                else:
                    mask = getattr(tokenizer, 'mask_token_id', None)
                    if mask is None:
                        raise ValueError('tokenizer has no mask token')
                    ids = inputs['input_ids'][0].clone()
                    positions = (ids == mask).nonzero(as_tuple=False).flatten()
                    if not positions.numel():
                        raise ValueError('masked LM requires a mask token')
                    logits = model(**inputs).logits[0]
                    ids[positions] = logits[positions].argmax(-1)
                    text, count = tokenizer.decode(ids, skip_special_tokens=True), int(positions.numel())
                check_cancel()
        finally:
            # Restore even heterogeneous training/eval flags, including errors.
            for module, training in modes:
                module.training = training
    return {'text': text[:24000], 'model': manifest['model']['id'], 'task': task,
            'scope': 'KCIA live effective weights (includes unpublished local adapter)',
            'precision': 'resident', 'device': str(target), 'tokens': count,
            'requested_max_tokens': tokens, 'effective_max_tokens': output_budget,
            'partial': timed_out, 'finish_reason': 'time_budget' if timed_out else 'complete',
            'time_budget_seconds': budget,
            'kv_cache': cache_used, 'kv_cache_reason': cache_reason,
            'kv_cache_estimated_bytes': cache_estimate, 'kv_cache_retried': cache_retried,
            'last_logit_only': last_logit_only,
            'chat_format': ('native' if chat_native else 'plain-completion') if chat_native is not None else None,
            **metadata}
