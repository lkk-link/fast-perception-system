#!/usr/bin/python3
"""Forward exactly four read-only Jetson queries from an isolated Python container.
No substitutions, caching or parsing of the measurements. A tool error stops the caller.
"""
import json, os, signal, socket, socketserver, struct, subprocess, sys, time, threading
from pathlib import Path

allowed = {
    ('jetson_clocks','--show'): '/usr/bin/jetson_clocks',
    ('nvpmodel','-q','--verbose'): '/usr/sbin/nvpmodel',
    ('tegrastats','--interval','100'): '/usr/bin/tegrastats',
    ('dmesg','--color=never'): '/usr/bin/dmesg',
}
def sockpath():
    return str(Path(os.environ['TEST'])/'runtime'/'jetson-read.sock')

def readn(s,n):
    result = bytearray()
    while len(result)<n:
        chunk=s.recv(n-len(result))
        if not chunk: raise RuntimeError('Jetson tool connection terminated')
        result.extend(chunk)
    return bytes(result)

def client(query):
    if tuple(query) not in allowed:
        raise ValueError('Only read-only runtime queries supported')
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(12)
        s.connect(sockpath())
        s.sendall(json.dumps(query).encode()+b'\n')
        while True:
            what,n=struct.unpack('!bi', readn(s,5))
            if what==0: return n
            os.write(what,readn(s,n))

class ReadOnly(socketserver.StreamRequestHandler):
    def handle(self):
        s=self.request
        s.settimeout(3)
        _,uid,_=struct.unpack('3i',s.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
        if uid!=os.getuid(): return
        q=tuple(json.loads(self.rfile.readline(128)))
        if q not in allowed: return
        def send(fd, b):
            s.sendall(struct.pack('!bi',fd,len(b))+b)
        command=['/usr/bin/sudo','-n','--',allowed[q],*q[1:]]
        if q[0]=='tegrastats':
            p=subprocess.Popen(command,stdout=subprocess.PIPE,stdin=subprocess.DEVNULL,preexec_fn=os.setpgrp)
            try:
                for line in p.stdout: send(1,line)
                rc=p.wait()
            except (BrokenPipeError,ConnectionError,TimeoutError):
                return
            finally:
                p.stdout.close()
                if p.poll() is None:
                    try:
                        p.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        p.terminate()
                        p.wait(timeout=3)
        else:
            r=subprocess.run(command,stdin=subprocess.DEVNULL,capture_output=True,timeout=10)
            for fd,b in [(1,r.stdout),(2,r.stderr)]:
                for i in range(0,len(b),16384): send(fd,b[i:i+16384])
            rc=r.returncode
        s.sendall(struct.pack('!bi',0,rc))

if __name__=='__main__':
    if sys.argv[1:]==['serve'] and not os.geteuid()==0:
        os.umask(0o077)
        with socketserver.ThreadingUnixStreamServer(sockpath(),ReadOnly) as service:
            service.timeout=0.5
            until=time.monotonic()+3600
            flag=Path(sockpath()+'.stop.'+str(os.getpid()))
            try:
                while time.monotonic()<until and not flag.exists():
                    service.handle_request()
            finally:
                Path(sockpath()).unlink(missing_ok=True)
    else:
        try:
            sys.exit(client([Path(sys.argv[0]).name]+sys.argv[1:]))
        except BrokenPipeError:
            sys.exit(1)
