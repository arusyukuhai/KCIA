"""Data-only chat history validation and safe tokenizer prompt formatting for EVAL."""
from __future__ import annotations


def validate_chat_messages(messages):
    if not isinstance(messages,list) or not 1<=len(messages)<=24:
        raise ValueError('Chat history must have 1..24 messages')
    cleaned=[];size=0
    for index,item in enumerate(messages):
        if not isinstance(item,dict) or set(item)!={'role','content'}:
            raise ValueError('Chat message must contain role and content only')
        role=item['role'];content=item['content']
        if role not in ('system','user','assistant') or not isinstance(content,str):
            raise ValueError('Chat message has invalid role/content')
        if not content.strip() or len(content)>4000 or '\x00' in content:
            raise ValueError('Chat message must have 1..4000 nonblank characters')
        if role=='system' and index!=0:
            raise ValueError('System message may only appear first')
        if role=='assistant' and (not cleaned or cleaned[-1]['role']!='user'):
            raise ValueError('Chat must start with a user message after optional system message')
        if index and role==cleaned[-1]['role']:
            raise ValueError('Chat roles must alternate')
        if index and role=='system':raise ValueError('Only one initial system message is allowed')
        cleaned.append({'role':role,'content':content})
        size+=len(content)
    if cleaned[-1]['role']!='user':
        raise ValueError('Chat must end with a user message')
    if size>8000:raise ValueError('Chat history exceeds 8000 characters')
    return cleaned


def render_chat_prompt(tokenizer,messages):
    messages=validate_chat_messages(messages)
    if getattr(tokenizer,'chat_template',None):
        # Only tokenizer-owned formatting metadata, never eval() / custom Python.
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if not isinstance(prompt,str) or not prompt:
            raise ValueError('Tokenizer returned an empty chat prompt')
        return prompt,True
    # Base completion models (e.g. TinyStories) have no native chat protocol.
    # The result is a plain text completion, not a chat-instruct capability.
    prompt=''
    for message in messages:
        label={'system':'System','user':'User','assistant':'Assistant'}[message['role']]
        prompt+=label+': '+message['content']+'\n'
    return prompt+'Assistant:',False

# Only recognized, tokenizer-registered boundaries are treated as special IDs.
# Never stop on all special IDs (e.g. <think>, </think>, or padding).
TURN_END = ('<|im_end|>', '<|eot_id|>', '<|end_of_turn|>', '<end_of_turn>', '<|endoftext|>', '<|end|>', '<|eom_id|>', '<|return|>')
TURN_START = ('<|im_start|>', '<|start_header_id|>', '<start_of_turn>', '<|start_of_turn|>', '<|user|>', '<|system|>', '<|assistant|>', '[INST]')


def eos_ids(tokenizer, model, *, chat=False):
    result=[]
    for source in (getattr(model,'generation_config',None),getattr(model,'config',None),tokenizer):
        value=getattr(source,'eos_token_id',None)
        for item in (value if isinstance(value,(list,tuple)) else [value]):
            if type(item) is int and item>=0 and item not in result:result.append(item)
    if chat:
        specials=set(getattr(tokenizer,'all_special_tokens',[]) or [])
        # Some tokenizers register added tokens without marking them special.
        template=getattr(tokenizer,'chat_template','') or ''
        vocab=getattr(tokenizer,'get_added_vocab',lambda:{})()
        for marker in TURN_END+TURN_START:
            if marker in specials or (marker in vocab and marker in str(template)):
                token=tokenizer.convert_tokens_to_ids(marker)
                if type(token) is int and token>=0 and token!=getattr(tokenizer,'unk_token_id',None) and token not in result:
                    result.append(token)
    return result


def stop_sequences(tokenizer, native):
    if native is None:return []
    # Base model fallback: stop when it starts role-playing the next turn.
    markers=() if native else ('\nUser:', '\nSystem:', '\nAssistant:')
    if native:
        # Native template literals that are not single special tokens.
        template=str(getattr(tokenizer,'chat_template','') or '')
        markers=tuple(m for m in TURN_END+TURN_START if m in template)
    result=[]
    for marker in markers:
        try:ids=tokenizer.encode(marker,add_special_tokens=False)
        except (AttributeError,TypeError,ValueError):continue
        if ids and len(ids)<=24 and all(type(i) is int and i>=0 for i in ids):
            if len(ids)==1 and ids[0]==getattr(tokenizer,'unk_token_id',None):continue
            if ids not in result:result.append(list(ids))
    return result


def matched_suffix(ids,sequences):
    return max((len(s) for s in sequences if len(ids)>=len(s) and ids[-len(s):]==s),default=0)


def trim_completion(ids,sequences,stop_ids):
    # Remove the earliest generated boundary, never scan the prompt itself.
    values=ids.tolist()
    for i,token in enumerate(values):
        if token in stop_ids:return ids[:i]
        for seq in sequences:
            if values[i:i+len(seq)]==seq:return ids[:i]
    return ids
