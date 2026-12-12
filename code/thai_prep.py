import re
from pythainlp.tokenize import word_tokenize
from pythainlp.corpus import thai_stopwords
SW=set(thai_stopwords())
def prep(text):
    toks=word_tokenize(str(text),engine='newmm',keep_whitespace=False)
    out=[t for t in toks if t.strip() and t not in SW and not re.fullmatch(r'[\d\W_]+',t)]
    return ' '.join(out)
