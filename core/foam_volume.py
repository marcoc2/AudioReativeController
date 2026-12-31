"""Foam as a volume: a thin 3D fluid on a floor, seen from straight above. GPU (compute shaders, OpenGL 4.3).

The foam is made up to a height that changes from place to place (strands that point outwards, round heads in the
middle), and a small fluid (velocity, swirl put back, pressure) carries it, so it folds and overhangs. What pushes it is
never drawn: a ``front`` is a ring that runs outwards and takes the foam behind it along; a ``wall`` is a line nothing can
stand on. The picture is marched from above, with the foam's own shadow under a low lamp.

Places are in units of the frame's short side, from the middle, y up; times in seconds. Fronts and walls are the rows of
core/foam.FoamSystem.step. All that is the same up a column is worked out once, in 2D (_COLUMN).
"""
from __future__ import annotations

import numpy as np

from core.foam import _NOISE, FRONTS, STEP, WALLS

_COMMON = "#version 430\nlayout(local_size_x=8,local_size_y=8,local_size_z=4) in;\n"+_NOISE+"""
uniform vec2 half_; uniform float top, dt, now; uniform int fronts, walls;
uniform vec4 front[16], front2[16], wall[8], wall2[8]; uniform float size, ragged, puff, fibre, height, life, boil, whirl, burst;
vec3 place(vec3 c, vec3 n){ vec3 u=(c+0.5)/n; return vec3((u.xy-0.5)*2.0*half_, u.z*top); }
vec3 at(vec3 P){ return vec3(P.xy/(2.0*half_)+0.5, P.z/top); }
float shape(vec2 p,int i){ vec4 w=wall[i],v=wall2[i]; float c=cos(v.z),s=sin(v.z); p-=v.xy; p=vec2(c*p.x+s*p.y,c*p.y-s*p.x);
  if(v.w>2.5){float a=atan(p.x,p.y),n=6.2831853/v.w; return length(p)*cos(a-n*floor(a/n+0.5))-w.x;}
  if(v.w>0.5){float a=length(p)-w.x,b=w.y-abs(p.y),k=w.z,m=max(k-abs(a-b),0.0)/k; return max(a,b)+m*m*k*0.25;}
  vec2 q=abs(p)-w.xy+w.z; return length(max(q,0.0))+min(max(q.x,q.y),0.0)-w.z; }
float reach(vec2 p){ float a=atan(p.y,p.x); vec3 q=vec3(cos(2.0*a),sin(2.0*a),0.3*now)*1.3+40.0; return size*(1.0+ragged*(1.4*noise(q)+0.5*noise(q*5.0)+0.25*noise(q*17.0)-1.05)); }
// nearly the same on either side of the middle, as the shapes that push are
vec2 fold(vec2 p){ float s=p.x/sqrt(p.x*p.x+0.0025); return vec2(p.x*s+0.05*s*sin(5.0*p.y+2.0), p.y+0.05*s*cos(4.0*p.x)); }
"""
_DOMES = """
float domes(vec3 p){ vec3 i=floor(p),f=p-i; float best=9.0; for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){ vec3 c=vec3(x,y,z),a=c+vec3(cell(i+c),cell(i+c+37.0),cell(i+c+91.0))-f; best=min(best,dot(a,a)); } return 1.0-min(best,1.0); }
float heads(vec2 p){ vec2 b=vec2(noise(vec3(p*13.0+5.0,0.4*now)),noise(vec3(p*13.0+55.0,0.4*now)))-0.5; p+=b*0.05; return 0.62*domes(vec3(p*15.0+60.0,0.6*now))+0.26*domes(vec3(p*34.0+20.0,0.9*now))+0.12*domes(vec3(p*75.0+90.0,1.2*now)); }
"""
_CURL = _COMMON + """
layout(rgba16f,binding=0) writeonly uniform image3D o; uniform sampler3D vel;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; ivec3 m=n-1;
  #define V(d) texelFetch(vel,clamp(c+d,ivec3(0),m),0).xyz
  vec3 a=V(ivec3(1,0,0))-V(ivec3(-1,0,0)),b=V(ivec3(0,1,0))-V(ivec3(0,-1,0)),e=V(ivec3(0,0,1))-V(ivec3(0,0,-1));
  vec3 w=0.5*vec3(b.z-e.y,e.x-a.z,a.y-b.x); imageStore(o,c,vec4(w,length(w))); }"""
_FORCE = _COMMON + _DOMES+"""
layout(rgba16f,binding=0) writeonly uniform image3D o; uniform sampler3D vel, curl, dens; uniform float confine;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; ivec3 m=n-1; vec3 N=vec3(n),P=place(vec3(c),N);
  vec3 u=texelFetch(vel,c,0).xyz, mid=texture(vel,at(P-0.5*dt*u)).xyz, v=texture(vel,at(P-dt*mid)).xyz;
  #define W(d) texelFetch(curl,clamp(c+d,ivec3(0),m),0).w
  vec3 g=vec3(W(ivec3(1,0,0))-W(ivec3(-1,0,0)),W(ivec3(0,1,0))-W(ivec3(0,-1,0)),W(ivec3(0,0,1))-W(ivec3(0,0,-1)));
  v+=dt*confine*cross(g/(length(g)+1e-3),texelFetch(curl,c,0).xyz);
  float d=texture(dens,at(P)).x, r=length(P.xy)+1e-5; vec2 out_=P.xy/r, f=fold(P.xy);
  // puffs well up here and sink there; the deeper the foam the stronger
  float up=d>0.02?heads(f)-0.52:0.0;
  float middle=smoothstep(0.27,0.08,r);
  v.z+=dt*d*puff*(up*(1.5+2.5*middle)-14.0*max(P.z/height-1.15,0.0)); 
  vec3 q=vec3(f*22.0,P.z*22.0+0.8*now); v+=dt*boil*d*(vec3(noise(q+7.0),noise(q+47.0),noise(q+87.0))-0.5)*5.0;
  v.xy+=dt*whirl*vec2(-out_.y,out_.x)*r*2.0; v*=exp(-dt*1.6);
  if(burst>0.0) v+=burst*vec3(out_*(0.6+1.8*noise(vec3(P.xy*30.0,3.0))),0.6*noise(vec3(P.xy*20.0,9.0)));
  for(int i=0;i<fronts;i++){ float off=r-front[i].x,w=front[i].y+0.002;
    if(abs(off)<w){ v.xy=out_*front[i].z; }
    else if(off<0.0){ float near=exp((off+w)/front2[i].y)*front[i].w; v.xy+=(out_*front[i].z*near-v.xy*near)*(1.0-exp(-60.0*dt)); } }
  for(int i=0;i<walls;i++){ if(wall[i].w<=0.0) continue; float s=shape(P.xy,i); if(abs(s)<wall[i].w+0.004){ vec2 k=vec2(shape(P.xy+vec2(1e-3,0),i)-shape(P.xy-vec2(1e-3,0),i),shape(P.xy+vec2(0,1e-3),i)-shape(P.xy-vec2(0,1e-3),i)); k/=length(k)+1e-9; v.xy-=k*dot(k,v.xy); } }
  if(c.z==0) v.z=max(v.z,0.0); if(any(equal(c.xy,ivec2(0)))||any(equal(c.xy,m.xy))) v.xy*=0.0;
  imageStore(o,c,vec4(clamp(v,-3.0,3.0),0)); }"""
_DIV = _COMMON + """
layout(r32f,binding=0) writeonly uniform image3D o; uniform sampler3D vel; uniform vec3 cell_;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; ivec3 m=n-1;
  vec3 a=V(1,0,0),b=V(-1,0,0); }""".replace("vec3 a=V(1,0,0),b=V(-1,0,0);", """
  #define V(d) texelFetch(vel,clamp(c+d,ivec3(0),m),0)
  float lo=c.z==0?-V(ivec3(0)).z:V(ivec3(0,0,-1)).z;
  float d=(V(ivec3(1,0,0)).x-V(ivec3(-1,0,0)).x)/(2.0*cell_.x)+(V(ivec3(0,1,0)).y-V(ivec3(0,-1,0)).y)/(2.0*cell_.y)+(V(ivec3(0,0,1)).z-lo)/(2.0*cell_.z); imageStore(o,c,vec4(d));""")
_JACOBI = _COMMON + """
layout(r32f,binding=0) writeonly uniform image3D o; uniform sampler3D prs, div; uniform vec3 cell_;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; ivec3 m=n-1; vec3 k=1.0/(cell_*cell_);
  #define Q(d) texelFetch(prs,clamp(c+d,ivec3(0),m),0).x
  float up=c.z==m.z?0.0:Q(ivec3(0,0,1));
  float s=(Q(ivec3(1,0,0))+Q(ivec3(-1,0,0)))*k.x+(Q(ivec3(0,1,0))+Q(ivec3(0,-1,0)))*k.y+(up+Q(ivec3(0,0,-1)))*k.z;
  imageStore(o,c,vec4((s-texelFetch(div,c,0).x)/(2.0*(k.x+k.y+k.z)))); }"""
_GRAD = _COMMON + """
layout(rgba16f,binding=0) writeonly uniform image3D o; uniform sampler3D vel, prs; uniform vec3 cell_;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; ivec3 m=n-1;
  #define Q(d) texelFetch(prs,clamp(c+d,ivec3(0),m),0).x
  float up=c.z==m.z?0.0:Q(ivec3(0,0,1));
  vec3 g=vec3(Q(ivec3(1,0,0))-Q(ivec3(-1,0,0)),Q(ivec3(0,1,0))-Q(ivec3(0,-1,0)),up-Q(ivec3(0,0,-1)))/(2.0*cell_);
  imageStore(o,c,vec4(texelFetch(vel,c,0).xyz-g,0)); }"""
_MOVE = _COMMON + """
layout(r16f,binding=0) writeonly uniform image3D o; uniform sampler3D dens, vel;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; vec3 P=place(vec3(c),vec3(n));
  vec3 u=texture(vel,at(P)).xyz; u=texture(vel,at(P-0.5*dt*u)).xyz; imageStore(o,c,vec4(textureLod(dens,at(P-dt*u),0.0).x)); }"""
_COLUMN = _COMMON.replace("local_size_z=4","local_size_z=1")+_DOMES+"""
layout(rgba16f,binding=0) writeonly uniform image2D o;       // how high it is made, whether here, how fast, and whether anything may stand here
float fur(vec2 p,float r){ vec2 d=p/max(r,1e-4); vec2 b=vec2(noise(vec3(p*15.0+11.0,0.3*now)),noise(vec3(p*15.0+71.0,0.3*now)))-0.5, e=vec2(noise(vec3(p*48.0+31.0,0.5*now)),noise(vec3(p*48.0+91.0,0.5*now)))-0.5; d+=b*0.10+e*0.05; float l=r+b.x*0.06+e.y*0.02;
  return noise(vec3(d*46.0+90.0,l*22.0-0.4*now))*0.30+noise(vec3(d*110.0+200.0,l*40.0-0.6*now))*0.40+noise(vec3(d*230.0+300.0,l*70.0))*0.30; }
void main(){ ivec2 c=ivec2(gl_GlobalInvocationID.xy),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; vec2 p=((vec2(c)+0.5)/vec2(n)-0.5)*2.0*half_;
  float r=length(p)+1e-5, ahead=9.0, lip=0.0, stand=1.0, rest=0.0; int last=-1;
  for(int k=0;k<fronts;k++){ float off=r-front[k].x; if(off<0.0){ if(-off<ahead){ ahead=-off; last=k; } lip=max(lip,front2[k].x*exp((off+front[k].y)/0.012)); } stand*=smoothstep(front[k].y*0.75,front[k].y+0.0015,abs(off)); }
  for(int k=0;k<walls;k++) if(wall[k].w>0.0) stand*=smoothstep(wall[k].w*0.75,wall[k].w+0.0015,abs(shape(p,k)));
  if(last>=0&&front2[last].z>0.0){ float gone=ahead/max(front[last].z,0.1),k=fract((r+0.06*gone)/front2[last].w); rest=front2[last].z*(pow(k,2.5)-0.42-0.55*smoothstep(0.10,0.0,abs(k-0.06)))*exp(-gone/0.42)*smoothstep(0.0,0.05,ahead); }
  vec2 side=half_-0.030-abs(p)+0.010*(noise(vec3(p*60.0,now))-0.5); stand*=smoothstep(0.0,0.004,min(side.x,side.y));      // it ends a little before the picture does
  float middle=smoothstep(0.27,0.10,r+0.10*(noise(vec3(p*9.0,0.2*now))-0.5)), in_=smoothstep(0.0,0.05,reach(p)-r);
  float up=(heads(fold(p))-0.60)*4.0*puff-1.1*exp(-r*r/0.0010);
  float h=height*(0.72+fibre*(fur(p,r)-0.5)*(1.0-0.75*middle)*1.6+0.75*middle*up+0.30*lip+0.40*rest+0.16*(noise(vec3(p*11.0,0.3*now+9.0))-0.5));
  imageStore(o,c,vec4(h,in_,1.0-exp(-(7.0+2.0*middle+40.0*exp(-ahead/0.05))*dt),stand)); }"""
_KEEP = _COMMON + """
layout(r16f,binding=0) writeonly uniform image3D o; uniform sampler3D dens, moved, vel; uniform sampler2D column;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; vec3 P=place(vec3(c),vec3(n)); vec4 m=texelFetch(column,c.xy,0);
  float d=texelFetch(moved,c,0).x, was=texelFetch(dens,c,0).x;
  if(d+was>1e-3){ vec3 u=texture(vel,at(P)).xyz; u=texture(vel,at(P-0.5*dt*u)).xyz;
    d+=0.5*(was-textureLod(moved,at(P+dt*u),0.0).x);
    vec3 b=at(P-dt*u)*vec3(n)-0.5; ivec3 i=ivec3(floor(b)); float lo=9.0,hi=0.0; for(int k=0;k<8;k++){ float s=texelFetch(dens,clamp(i+ivec3(k&1,(k>>1)&1,k>>2),ivec3(0),n-1),0).x; lo=min(lo,s); hi=max(hi,s); }
    d=clamp(d,lo,hi); }
  float want=m.y*smoothstep(0.005,-0.005,P.z-m.x);
  d+=max(want-d,0.0)*m.z; float loose=P.z<m.x?1.0-m.y:1.0; d*=exp(-dt*loose/life); d-=dt*(1.0-m.y)*1.8+dt*loose*0.6; if(burst>0.0) d*=0.35; d*=m.w;
  imageStore(o,c,vec4(clamp(d,0.0,1.5))); }"""
_HALF = """#version 430
layout(local_size_x=8,local_size_y=8,local_size_z=4) in; layout(r16f,binding=0) writeonly uniform image3D o; uniform sampler3D dens;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; imageStore(o,c,vec4(textureLod(dens,(vec3(c)+0.5)/vec3(n),0.0).x)); }"""
_SHADE = _COMMON + """
layout(rg16f,binding=0) writeonly uniform image3D o; uniform sampler3D half1, half2; uniform vec3 lamp; uniform float thick;
void main(){ ivec3 c=ivec3(gl_GlobalInvocationID),n=imageSize(o); if(any(greaterThanEqual(c,n))) return; vec3 P=place(vec3(c),vec3(n));
  float s=0.0,k=0.0,l=0.003; for(int i=0;i<18;i++){ vec3 q=P+lamp*(l+k); if(q.z>top) break; s+=l*texture(half1,at(q)).x; k+=l; l*=1.17; }
  float a=0.0,e=0.0; l=0.005; for(int i=0;i<9;i++){ vec3 q=P+vec3(0,0,l+e); if(q.z>top) break; a+=l*(i<4?texture(half1,at(q)).x:texture(half2,at(q)).x); e+=l; l*=1.25; }
  imageStore(o,c,vec4(exp(-s*thick*0.35),exp(-a*thick*0.12),0,0)); }"""
_VS = "#version 430\nout vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(uv*2.0-1.0,0,1); }"
_LOOK = """#version 430
in vec2 uv; out vec3 o; uniform sampler3D dens, shade; uniform vec2 A,half_; uniform float top,thick,light; uniform vec3 lamp,pale,deep,cell_;
vec3 at(vec3 P){ return vec3(P.xy/(2.0*half_)+0.5,P.z/top); }
void main(){ vec2 p=(uv-0.5)*A; vec3 eye=vec3(0,0,2.2), dir=normalize(vec3(p,0.6*top)-eye); float t=(top-eye.z)/dir.z, dz=top/110.0, T=1.0; vec3 sum=vec3(0);
  float j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(0.06711056,0.00583715))));
  for(int i=0;i<110;i++){ vec3 P=eye+dir*(t+dz*(float(i)+j)); if(P.z<0.0) break; vec3 u=at(P); float d=max(texture(dens,u).x-0.08,0.0)*1.087; if(d<=0.0) continue;
    float a=1.0-exp(-d*thick*dz); vec3 h=vec3(1.3*cell_.xy,1.3*cell_.z);
    vec3 g=vec3(texture(dens,at(P+vec3(h.x,0,0))).x-texture(dens,at(P-vec3(h.x,0,0))).x,texture(dens,at(P+vec3(0,h.y,0))).x-texture(dens,at(P-vec3(0,h.y,0))).x,texture(dens,at(P+vec3(0,0,h.z))).x-texture(dens,at(P-vec3(0,0,h.z))).x)/h;
    vec3 n=-g/(length(g)+12.0); vec2 s=texture(shade,u).xy; float k=0.5+0.5*dot(n,lamp);
    float e=s.x*(0.05+1.35*k*k*k)+s.y*(0.13+0.17*n.z)+0.55*pow(1.0-abs(n.z),3.0)*s.y*s.y; sum+=T*a*mix(deep,pale,clamp(e*1.1,0.0,1.0))*e; T*=1.0-a; if(T<0.01) break; }
  vec3 c=sum*light; o=pow(1.0-exp(-1.7*c),vec3(0.9)); }"""


class FoamVolume:
    """The foam. ``step`` moves it on by 1/120 s, ``render`` gives the picture."""

    SWEEPS = 14                           # of the pressure, each step

    def __init__(self, width: int, height: int, fine: int = 900, coarse: int = 240, deep: int = 48, top: float = 0.16):
        """``fine``: cells of foam across the short side (never more than the picture can show); ``coarse``: of its motion."""
        from core import gpu
        self.ctx = ctx = gpu.context()
        if ctx.version_code < 430:
            raise RuntimeError("foam needs OpenGL 4.3 (compute shaders)")
        self.W, self.H = int(width), int(height)
        short = min(self.W, self.H)
        self.A = (self.W / short, self.H / short)
        self.half, self.top = (self.A[0] * 0.515, self.A[1] * 0.515), float(top)
        fine = max(96, min(int(fine), int(0.85 * short)))
        dims = lambda n, z: (int(n * 2 * self.half[0]), int(n * 2 * self.half[1]), int(z))      # noqa: E731
        slow, quick = dims(min(coarse, fine), deep * 3 // 4), dims(fine, deep)
        halved = tuple(n // 2 for n in quick)
        self.vel, self.curl = [self._grid(slow, 4) for _ in range(2)], self._grid(slow, 4)
        self.prs, self.div = [self._grid(slow, 1, "f4") for _ in range(2)], self._grid(slow, 1, "f4")
        self.dens, self.moved = [self._grid(quick, 1) for _ in range(2)], self._grid(quick, 1)
        self.half1, self.half2, self.shade = self._grid(halved, 1), self._grid(tuple(n // 2 for n in halved), 1), self._grid(halved, 2)
        self.column = ctx.texture(quick[:2], 4, dtype="f2")
        shaders = dict(curl=_CURL, force=_FORCE, div=_DIV, jacobi=_JACOBI, grad=_GRAD, move=_MOVE, column=_COLUMN, keep=_KEEP, half=_HALF, shade=_SHADE)
        self._cs = {k: ctx.compute_shader(v) for k, v in shaders.items()}
        self._look = ctx.program(vertex_shader=_VS, fragment_shader=_LOOK)
        self._tri = ctx.vertex_array(self._look, [])
        self._out = ctx.framebuffer([ctx.texture((self.W, self.H), 3, dtype="f1")])
        cell = lambda n: (2 * self.half[0] / n[0], 2 * self.half[1] / n[1], self.top / n[2])     # noqa: E731
        self._cell, self._fine = cell(slow), cell(quick)
        self.clear()

    def _grid(self, size, parts, dtype="f2"):
        t = self.ctx.texture3d(size, parts, dtype=dtype)
        t.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        t.repeat_x = t.repeat_y = t.repeat_z = False
        return t

    def clear(self) -> None:
        self.tick, self.now = 0, 0.0
        for t in (*self.vel, *self.prs, *self.dens, self.half1):
            t.write(bytes(t.size[0] * t.size[1] * t.size[2] * t.components * (4 if t.dtype == "f4" else 2)))

    @staticmethod
    def _set(prog, values) -> None:
        for k, v in values.items():
            if k in prog:
                if isinstance(v, np.ndarray):
                    prog[k].write(v.astype("f4").tobytes())
                else:
                    prog[k].value = v

    def _run(self, name, out, values, **grids) -> None:
        prog = self._cs[name]
        for i, (k, t) in enumerate(grids.items()):
            t.use(i)
            values = {**values, k: i}
        self._set(prog, values)
        out.bind_to_image(0, read=False, write=True)
        n = (*out.size, 1)[:3]
        prog.run(-(-n[0] // 8), -(-n[1] // 8), -(-n[2] // 4))
        self.ctx.memory_barrier()

    def step(self, fronts=(), walls=(), size=0.7, ragged=0.12, puff=1.0, fibre=0.5, height=0.075, life=0.5, boil=1.0, whirl=0.0,
             burst=0.0, confine=0.35, now=None) -> None:
        """``puff``: how much the middle heaves; ``fibre``: how deep the strands are; ``height``: of the foam."""
        f, w = np.zeros((2, FRONTS, 4), np.float32), np.zeros((2, WALLS, 4), np.float32)
        fronts, walls = list(fronts)[-FRONTS:], list(walls)[:WALLS]
        for i, row in enumerate(fronts):
            row = (*row, 0.0, 0.06)[:8] if len(row) < 8 else row
            f[0, i], f[1, i] = row[:4], row[4:8]
        for i, row in enumerate(walls):
            w[0, i], w[1, i] = row[:4], row[4:]
        self.tick += 1
        self.now = float(self.tick * STEP if now is None else now)
        u = dict(half_=self.half, top=self.top, dt=STEP, now=self.now, fronts=len(fronts), walls=len(walls), front=f[0], front2=f[1], wall=w[0], wall2=w[1],
                 size=float(size), ragged=float(ragged), puff=float(puff), fibre=float(fibre), height=float(height), life=float(life), boil=float(boil),
                 whirl=float(whirl), burst=float(burst), confine=float(confine), cell_=self._cell)
        self._run("curl", self.curl, u, vel=self.vel[0])
        self._run("force", self.vel[1], u, vel=self.vel[0], curl=self.curl, dens=self.half1)
        self._run("div", self.div, u, vel=self.vel[1])
        for _ in range(self.SWEEPS):
            self._run("jacobi", self.prs[1], u, prs=self.prs[0], div=self.div)
            self.prs.reverse()
        self._run("grad", self.vel[0], u, vel=self.vel[1], prs=self.prs[0])
        self._run("move", self.moved, u, dens=self.dens[0], vel=self.vel[0])
        self._run("column", self.column, u)
        self._run("keep", self.dens[1], u, dens=self.dens[0], moved=self.moved, vel=self.vel[0], column=self.column)
        self.dens.reverse()
        self._run("half", self.half1, u, dens=self.dens[0])

    def render(self, light=1.0, thick=170.0, lamp=(-0.45, 0.72, 0.55), pale=(0.80, 0.84, 0.92), deep=(0.42, 0.38, 0.54)) -> np.ndarray:
        lamp = tuple(np.asarray(lamp, float) / np.linalg.norm(lamp))
        u = dict(half_=self.half, top=self.top, lamp=lamp, thick=float(thick))
        self._run("half", self.half2, u, dens=self.half1)
        self._run("shade", self.shade, u, half1=self.half1, half2=self.half2)
        self.dens[0].use(0), self.shade.use(1)
        self._set(self._look, dict(u, dens=0, shade=1, A=self.A, light=float(light), pale=tuple(pale), deep=tuple(deep), cell_=self._fine))
        self._out.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.disable(self.ctx.DEPTH_TEST | self.ctx.CULL_FACE | self.ctx.BLEND)
        self._tri.render(self.ctx.TRIANGLES, vertices=3)
        return np.frombuffer(self._out.read(components=3, alignment=1), np.uint8).reshape(self.H, self.W, 3)[::-1].copy()
