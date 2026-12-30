from openai import OpenAI
import os, socket, time, json, pathlib
import db_search, docs_search, mail_search
import session

# load the instruction file
# the file format is:
def loader(file):
    abs_path = os.path.abspath(__file__)
    current_dir = os.path.dirname(abs_path)
    path =  pathlib.Path(os.path.join(current_dir, file))
    text = path.read_text()
    lines = text.split("\n")
    res = []
    for line in lines:
        try:
            line = line.strip()
            if not line.startswith("{"):
                continue
            res.append(json.loads(line))
        except:
            print("error parsing line:", line)
    print(f"loaded #{len(res)} instructions from {file}")
    return res

class LLM:
    def __init__(self, args, ctx=None):
        # params
        self.base_url  = args.get("AI_BASE_URL", os.getenv("AI_BASE_URL", "missing AI_BASE_URL"))
        self.api_key = args.get("AI_API_KEY", os.getenv("AI_API_KEY", "missing AI_API_KEY"))
        self.model = args.get("AI_CHAT_MODEL", os.getenv("AI_CHAT_MODEL", "missing AI_CHAT_MODEL"))
        self.rate = 0.01
        # services: ctx.MILVUS holds the documents imported by v1/docs (None when Milvus is down)
        self.milvus = getattr(ctx, "MILVUS", None)
        # documents are searched only for a signed-in user (v1/user), and only that user's documents
        self.user = session.current_user(ctx, args) if ctx is not None else None
        self.owner = session.owner_id(self.user) if self.user else ""
        self.sources = []
        # emails are searched only in the signed-in user's own mailbox session (v1/mail);
        # "mail": true says the browser thinks the mailbox is connected, to tell the user when it expired
        self.mail = str(args.get("mail")).lower() in ("true", "1") if self.owner else False
        self.mail_account = mail_search.account_for(ctx, self.owner) if self.owner else None
        self.db = args.get("db") in (True, "true", 1, "1") if self.owner else False
        self.db_account = db_search.account_for(ctx, self.owner) if self.db else None
        # urls
        self.ai = OpenAI(base_url=self.base_url, api_key=self.api_key)

        self.instruct = loader("doc.jsonl")
        print(self.model)
        print(self.instruct)

        self.messages = list(self.instruct)
        self.context = []
        if "messages" in args:
            self.context = args.get("messages", [])
            self.messages += self.context

    def welcome(self, args):
        text = f"Welcome to TruGPT\nHost:{self.base_url}\nModel:{self.model}\n"
        text += f"RAG has #{len(self.instruct)} instructions.\n"
        return self.text(args, text)

    def message(self, role, content):
        self.messages.append({"role": role, "content":content})

    def stream(self, args, lines):
        out = ""
        sock = None
        host = args.get("STREAM_HOST", "")
        port = int(args.get("STREAM_PORT") or "0")
        if host and port:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((host,port))
        try:
            for line in lines:
                if sock is not None:
                    #print(line + ":" + line.encode().hex())
                    sock.sendall(json.dumps(line).encode("utf-8"))
                    time.sleep(self.rate)
                out += line
        except OSError as e:
            # the browser closed the stream
            print("interrupted:", e)
        except Exception as e:
            print("AI request failed:", repr(e))
            error = f"\nError: the AI server request failed ({e.__class__.__name__})\n"
            if sock is not None:
                sock.sendall(json.dumps(error).encode("utf-8"))
            out += error
        if sock is not None:
            sock.close()
        return out

    def retrieve(self, inp):
        """Add matching document, email and database excerpts as a system message before the question."""
        mail = [{"source": "mail", **r} for r in mail_search.search(self.milvus, self.mail_account, inp)]
        found = docs_search.search(self.milvus, self.owner, inp) + mail + db_search.search(self.milvus, self.db_account, inp)
        # only the excerpts that fit, numbered as the model sees them: sources[i - 1] is the excerpt cited as [i]
        self.sources = docs_search.excerpts(found)
        msg = docs_search.context_message(self.sources)
        if msg:
            self.messages.append({"role": "system", "content": msg})

    def expired(self):
        """Tell the user which sign-in has expired: not left to the model, which may forget it."""
        if self.mail and not self.mail_account:
            yield "Your email session has expired: sign in to the mailbox again to use your emails.\n\n"
        if self.db and not self.db_account:
            yield "Your database session has expired: sign in to the database again to use its data.\n\n"

    def _ask(self, inp):
        yield from self.expired()
        self.retrieve(inp)
        self.messages.append({"role": "user", "content": inp})
        print(f"context: {len(self.context)}\ninstruct: {len(self.instruct)}\nmessages: {len(self.messages)}\nsources: {len(self.sources)}")
        stream = self.ai.chat.completions.create(
            model=self.model,
            messages=self.messages,
            stream=True
        )
        for chunk in stream:
            # ogni chunk è un oggetto tipo Event
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                yield content

    def ask(self, args, inp):
        st = self._ask(inp)
        return self.stream(args, st)

    def _text(self, lines):
        for line in lines.splitlines():
            for word in line.split(" "):
                yield word+" "
            yield "\n"

    def text(self, args, lines):
        return self.stream(args, self._text(lines))

    def _rag(self, args):
        for msg in self.instruct:
            yield f"- *{msg['role'].capitalize()}*: {msg['content']}\n"

    def rag(self, args):
        return self.stream(args, self._rag(args))
