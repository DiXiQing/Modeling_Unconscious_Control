import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
plt.rcParams.update({"font.family":"DejaVu Serif","mathtext.fontset":"dejavuserif","font.size":12})
NAVY="#1f3a5f"; BG="#f1f2f4"; OUT="#1d6f8a"; EDGE="#9aa3ad"
fig,ax=plt.subplots(figsize=(10,6.6)); ax.set_xlim(0,100); ax.set_ylim(0,66); ax.axis("off")
def panel(y,h,title,sub):
    ax.add_patch(FancyBboxPatch((0.5,y),99,h,boxstyle="round,pad=0,rounding_size=1.2",fc=BG,ec="none"))
    n=title.count("\n")
    ax.text(2.5,y+h/2+1.6+1.4*n,title,fontsize=13.5,weight="bold",color=NAVY,va="center",linespacing=1.1)
    ax.text(2.5,y+h/2-2.2-1.4*n,sub,fontsize=11,color="#555",va="center")
def box(x,y,w,h,txt,fs=13,fc="white",ec=NAVY,tc="black"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=0.8",fc=fc,ec=ec,lw=1.3))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,color=tc)
def arr(x1,y1,x2,y2):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=NAVY,lw=1.4,mutation_scale=14))
def outbox(y): box(86,y-2.6,12,5.2,r"$\hat{d}_t$ [mm]",fs=13,fc=OUT,ec=OUT,tc="white")
# Row 1 function approximation
y0=46; panel(y0,18.5,"Function\napproximation","current frame")
yc=y0+9.6
box(24,yc-2.8,12,5.6,r"$l_t,\ v_t,\ s$"); arr(36,yc,40,yc)
box(40,yc-4,40,8,r"$\hat{d}_t=f(l_t)+\dfrac{s-30}{10}\,g(l_t)+v_t\,h(l_t)$",fs=13)
ax.text(60,yc-6,r"$f,\ g,\ h$: cubic B-splines (10 basis functions each)",ha="center",fontsize=10.5,color="#555")
arr(80,yc,86,yc); outbox(yc)
# Row 2 MLP
y1=24; panel(y1,20.5,"MLP","last 5 frames")
labels=[r"$l_{t-4}$",r"$l_{t-3}$",r"$l_{t-2}$",r"$l_{t-1}$",r"$l_t$",r"$v_t$",r"$s$"]
cw,ch=8,2.35; top=y1+18.2; xs=22
for i,l in enumerate(labels):
    yy=top-(i+1)*ch
    ax.add_patch(plt.Rectangle((xs,yy),cw,ch,fc="white",ec=EDGE,lw=0.9))
    ax.text(xs+cw/2,yy+ch/2,l,ha="center",va="center",fontsize=11)
ym=top-3.5*ch
def layer(x,lab):
    for k,yy in enumerate([ym+5.4,ym+3,ym-3,ym-5.4]):
        ax.add_patch(Circle((x,yy),0.95,fc="white",ec=NAVY,lw=1.1))
    ax.text(x,ym+0.3,r"$\vdots$",ha="center",va="center",fontsize=12)
    ax.text(x,ym-6.8,lab,ha="center",va="top",fontsize=9.5,color="#555",linespacing=1.1)
arr(30.5,ym,40,ym); layer(43,"32 units, ReLU"); arr(45,ym,55.5,ym); layer(58.5,"32 units, ReLU"); arr(60.5,ym,70,ym)
ax.add_patch(Circle((72,ym),1.3,fc=OUT,ec=OUT)); ax.text(72,ym-6.8,"linear",ha="center",va="top",fontsize=10.5,color="#555")
arr(73.5,ym,86,ym); outbox(ym)
# Row 3 LSTM
y2=1; panel(y2,22,"LSTM","full history")
yl=y2+13
xs3=[24,38,64]; labs=[r"$\boldsymbol{x}_1$",r"$\boldsymbol{x}_2$",r"$\boldsymbol{x}_t$"]
for x,l in zip(xs3,labs):
    box(x-5,yl-2.6,10,5.2,"LSTM",fs=12,fc=NAVY,ec=NAVY,tc="white")
    arr(x,yl-8,x,yl-2.7); ax.text(x,yl-9.6,l,ha="center",va="center",fontsize=13)
arr(29,yl,33,yl); ax.text(31,yl+1.2,r"$\boldsymbol{h},\boldsymbol{c}$",ha="center",fontsize=10,color="#555")
arr(43,yl,48,yl); ax.text(51,yl,r"$\cdots$",ha="center",va="center",fontsize=14)
arr(54,yl,59,yl); ax.text(56.5,yl+1.2,r"$\boldsymbol{h},\boldsymbol{c}$",ha="center",fontsize=10,color="#555")
arr(69,yl,86,yl); ax.text(77.5,yl+1.2,"linear",ha="center",fontsize=10.5,color="#555")
outbox(yl)
ax.text(44,y2+19.3,r"1 layer, 32 units;   $\boldsymbol{x}_k=(l_k,\ v_k,\ s)$",ha="center",fontsize=10.5,color="#555")
plt.savefig("models.pdf",bbox_inches="tight",pad_inches=0.05)
plt.savefig("models.png",dpi=200,bbox_inches="tight",pad_inches=0.05)
