"""Chat protocol shared by data preparation, offline inference and evaluation."""
PAD, END, USER, ASSISTANT, SYSTEM = range(5)


def ordinary(tok, text):
    safe = text.strip().replace('<|', '＜|')
    return tok.encode(safe,add_special_tokens=False).ids


def prompt_ids(tok, history, question, room, memory=''):
    current = [USER, *ordinary(tok, question), END, ASSISTANT]
    if not question.strip():
        raise ValueError('请输入问题。')
    if len(current)>room:
        raise ValueError(f'当前消息需要 {len(current)} 个 token，可用空间为 {room}。请缩短消息或调低回复长度。')
    previous = []
    for user, reply in reversed(history):
        pair = [USER,*ordinary(tok,user),END,ASSISTANT,*ordinary(tok,reply),END]
        if len(pair)+len(previous)+len(current)>room:
            break
        previous = pair+previous
    if memory:
        note = [SYSTEM,*ordinary(tok,memory),END]
        if len(note)+len(previous)+len(current)<=room:
            previous = note+previous
    return previous+current


def encode_examples(tok, turns, context):
    question, reply = turns[-1]
    target = [*ordinary(tok,reply), END]
    if not reply.strip() or len(target)>context-2:
        raise ValueError("Answer too long or empty")
    prefix = prompt_ids(tok,turns[:-1],question,context+1-len(target))
    return prefix+target, len(prefix)
