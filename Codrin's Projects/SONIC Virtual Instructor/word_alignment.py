"""Force-align spoken words to CTC emissions on the actual TTS waveform."""
import re
import numpy as np

UNITS="zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS="zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def letters(word):
    def number(m):
        n=int(m[0])
        if n<20:
            return UNITS[n]
        if n<100:
            return TENS[n//10]+(UNITS[n%10] if n%10 else "")
        return "".join(UNITS[int(d)] for d in m[0])
    expanded=re.sub(r"\d+",number,word.casefold())
    return re.sub("[^a-z']","",expanded)


def align(reply,log_probs,vocab,seconds):
    words=reply.split()
    chars=[]
    owner=[]
    for i,word in enumerate(words):
        s=letters(word)
        if not s:
            continue
        if chars:
            chars.append(vocab["|"])
            owner.append(-1)
        chars.extend(vocab[c] for c in s)
        owner.extend([i]*len(s))
    if not chars or len(chars)>len(log_probs):
        return None
    states=np.zeros(len(chars)*2+1,np.int32)
    states[1::2]=chars
    skip=np.zeros(len(states),bool)
    skip[2:]=(states[2:]!=0)&(states[2:]!=states[:-2])
    prev=np.full(len(states),-np.inf)
    prev[:2]=log_probs[0,states[:2]]
    back=np.zeros((len(log_probs),len(states)),np.uint8)
    for i in range(1,len(log_probs)):
        from_one=np.r_[-np.inf,prev[:-1]]
        from_two=np.where(skip,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf)
        ways=np.stack((prev,from_one,from_two))
        choice=ways.argmax(0)
        back[i]=choice
        prev=ways.max(0)+log_probs[i,states]
    j=len(states)-2+int(prev[-1]>prev[-2])
    if not np.isfinite(prev[j]):
        return None
    path=np.zeros(len(log_probs),np.int32)
    for i in range(len(path)-1,-1,-1):
        path[i]=j
        j-=int(back[i,j])
    char_frames=np.full(len(path),-1,int)
    speaking=(path%2)==1
    char_frames[speaking]=np.asarray(owner)[path[speaking]//2]
    result=[]
    for i,word in enumerate(words):
        idx=np.flatnonzero(char_frames==i)
        if len(idx):
            start,end=idx[0]*seconds/len(path),(idx[-1]+1)*seconds/len(path)
            result.append(dict(start=round(start,4),end=round(min(end,seconds),4),text=word))
        elif result:
            result[-1]["text"]+=" "+word
    return result or None

