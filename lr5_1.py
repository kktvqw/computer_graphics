import numpy as np
from PIL import Image, ImageTk
from math import floor
import tkinter as tk
from numba import njit

@njit(cache = True)
def bar_cord( x, y, x0, y0, x1, y1, x2, y2): 
        lambda0 = ((x - x2) * (y1 - y2) - (x1 - x2) * (y - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
        lambda1 = ((x0 - x2) * (y - y2) - (x - x2) * (y0 - y2)) / ((x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2))
        lambda2 = 1.0 - lambda0 - lambda1
        return lambda0, lambda1, lambda2

# @njit(cache = True)
def vertex_normals (v, f):
    normals = np.zeros((v.shape[0],3), dtype = np.float32)
    for f0, f1, f2 in f:
                 x0, y0, z0 = v[f0]
                 x1, y1, z1 = v[f1]
                 x2, y2, z2 = v[f2]
                 n = normal( x0, y0, z0, x1, y1, z1, x2, y2, z2)

                 normals[f0] += n
                 normals[f1] += n
                 normals[f2] += n

    for i in range(len(normals)):
        nx, ny, nz = normals[i]
        len1 = np.sqrt(nx * nx + ny * ny + nz * nz)  
        if len1 > 0:
            normals[i, 0] = nx / len1
            normals[i, 1] = ny / len1
            normals[i, 2] = nz / len1

    return normals

@njit(cache = True)

def make_triangle( px0, py0, z0, px1, py1, z1, px2, py2, z2, i0, i1, i2, u0, v0, u1, v1, u2, v2, texture, zbuf,img_mat):   
        h, w = img_mat.shape[0:2]
        th, tw = texture.shape[0:2]

        xmin = int(min(min(px0, px1), px2))
        if(xmin < 0): xmin = 0
        ymin = int(min(min(py0, py1), py2))
        if(ymin < 0): ymin = 0

        xmax = int(max(max(px0, px1), px2))+1
        if(xmax > w): xmax = w
        ymax = int(max(max(py0, py1), py2))+1
        if(ymax > h): ymax = h

        for px in range(xmin, xmax):
            for py in range(ymin, ymax):
                bc0, bc1, bc2 = bar_cord(px + 0.5, py + 0.5, px0, py0, px1, py1, px2, py2)
                if(bc0 >= 0 and bc1 >= 0 and bc2 >= 0):
                    z = bc0 * z0 + bc1 * z1 + bc2 * z2
                    if(z < zbuf[py, px]):
                        zbuf[py, px] = z

                        u = bc0*u0 + bc1*u1 + bc2*u2
                        v = bc0*v0 + bc1*v1 + bc2*v2

                        img_mat[py, px,0] = texture[th - 1 - int(v*th), int(u*tw)][0]
                        img_mat[py,px,1] = texture[th - 1 - int(v*th), int(u*tw)][1]
                        img_mat[py,px,2] = texture[th - 1 - int(v*th), int(u*tw)][2]
                        
                        intens = -(bc0*i0 +bc1*i1 + bc2*i2)                        
                        img_mat[py, px,0] = -int(255 * texture[th - 1 - int(v*th), int(u*tw)][0])
                        img_mat[py,px,1] = -int(255 * texture[th - 1 - int(v*th), int(u*tw)][1])
                        img_mat[py,px,2] = -int(255 * texture[th - 1 - int(v*th), int(u*tw)][2])
 
@njit(cache = True)                     
def normal( x0, y0, z0, x1, y1, z1, x2, y2, z2):
        a = np.array([x1 - x2, y1 - y2, z1 - z2] )
        b = np.array([x1 - x0, y1 - y0, z1 - z0])
        return np.cross(a, b)
@njit(cache = True)

def cos_light(n):
        p = np.array([0, 0, 1])
        return (n[0]*p[0]+n[1]*p[1]+n[2]*p[2]) / (np.sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]) * np.sqrt(p[0]*p[0]+p[1]*p[1]+p[2]*p[2]))
@njit(cache = True)

def render_model(img_mat, zbuf, f, v, vn, vt, ft, scale,sx, sy, persp, text):
        img_mat[...] = 0
        zbuf [...] =  np.inf
        
        for i in range (len(f)):
            f0 = f[i][0]
            f1 = f[i][1]
            f2 = f[i][2]
            x0, y0, z0 = v[f0]
            x1, y1, z1 = v[f1]
            x2, y2, z2 = v[f2]

            ft0 = ft[i][0]
            ft1 = ft[i][1]
            ft2 = ft[i][2]
            u0, v0 = vt[ft0]
            u1, v1 = vt[ft1]
            u2, v2 = vt[ft2]

            c = cos_light(normal(x0, y0, z0, x1, y1, z1, x2, y2, z2))

            if(c<0):
                if persp:
                    if z0<=0 or z1<=0 or z2<=0:
                        continue
                    px0, py0 = x0 * scale/z0 + sx, -y0 * scale/z0 + sy
                    px1, py1 = x1 * scale/z1 + sx, -y1 * scale/z1 + sy
                    px2, py2 = x2 * scale/z2 + sx, -y2 * scale/z2 + sy

                else:
                    px0, py0 = x0 * scale + sx, -y0 * scale + sy
                    px1, py1 = x1 * scale + sx, -y1 * scale + sy
                    px2, py2 = x2 * scale + sx, -y2 * scale + sy
            
                i0 = cos_light(vn[f0])
                i1 = cos_light(vn[f1])
                i2 = cos_light(vn[f2])

                make_triangle(px0, py0, z0, px1, py1, z1, px2, py2, z2, i0, i1, i2, u0, v0, u1, v1, u2, v2, text, zbuf,img_mat)

class Scene:
    def __init__(self, filename = 'model.obj'):
        self.v = []
        self.f = []   
        self.vt = []
        self.ft = []  
        self.vn = []
        self.texture = []

        file = open(filename)
        for s in file:
            spl = s.split()
            if (len(spl) > 0 and spl[0] == 'v'):
                self.v.append([float(spl[1]), float(spl[2]), float(spl[3])])
            elif (len(spl) > 0 and spl[0] == 'f'):
                self.f.append([int(spl[1].split('/')[0]) - 1, int(spl[2].split('/')[0]) - 1, int(spl[3].split('/')[0]) - 1])
                self.ft.append([int(spl[1].split('/')[1]) - 1, int(spl[2].split('/')[1]) - 1, int(spl[3].split('/')[1]) - 1])
            elif (len(spl) > 0 and spl[0] == 'vt'):
                self.vt.append([float(spl[1]), float(spl[2])])
                 
        self.v=np.array(self.v)
        self.f=np.array(self.f)
        self.vt=np.array(self.vt)
        self.ft=np.array(self.ft)
        self.vn = vertex_normals(self.v, self.f)

        self.texture = np.array(Image.open('bunny-atlas.jpg').convert('RGB'))

class Renderer:
    def __init__(self, w, h, scale):
        self.w, self.h = w, h
        self.scale  = scale
        self.sx = self.w / 2.0
        self.sy = self.h / 2.0

        self.img_mat = np.zeros((self.w, self.h, 3), dtype = np.uint8)
        self.zbuf =  np.full((self.w, self.h), np.inf, dtype = np.float32)

        self.alpha,self.betta,self.gamma=0.0,0.0,0.0
        self.tx,self.ty,self.tz=0.0,0.0,1.0
        self.persp = True

    def get_R(self,alpha,betta,gamma):
        R1=np.array([
            [1,0,0],
            [0,np.cos(alpha),np.sin(alpha)],
            [0,-np.sin(alpha),np.cos(alpha)]
            
        ])
        R2=np.array([
             [np.cos(betta),0,np.sin(betta)],
             [0,1,0],
             [-np.sin(betta),0,np.cos(betta)]
        ])
        R3=np.array([
             [np.cos(gamma),np.sin(gamma),0],
             [-np.sin(gamma),np.cos(gamma),0],
             [0,0,1]
        ])
        return R1@R2@R3
    
    def transform(self,v,alpha,betta,gamma,tx,ty,tz):
         R=self.get_R(alpha,betta,gamma)
         return v@R+np.array([tx,ty,tz])
        
     
    def render(self, scene):
        ar = self.transform(scene.v,self.alpha,self.betta,self.gamma,self.tx,self.ty,self.tz)
        render_model(self.img_mat, self.zbuf, scene.f, ar, scene.vn, scene.vt, scene.ft, self.scale, self.sx, self.sy, self.persp, scene.texture)

        
class App:
    def __init__(self, scene, renderer, win_w = 900, win_h = 900):
        self.scene = scene
        self.renderer = renderer
        

        # Окно верхнего уровня
        self.root = tk.Tk()
        # Размеры окна
        self.root.geometry(f"{win_w}x{win_h}")
        # Область для рисования внутри окна
        self.canvas = tk.Canvas(self.root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.focus_set()
        # Обновление изображения при изменении размеров окна
        self.canvas.bind('<Configure>', lambda e: self._refit())
        # Привязка обработчика клавиш
        self.root.bind('<Key>', self.on_key)

        # Изображение внутри окна
        self.photo = None
        self.full_image = None
        self.render()
    

    def on_key(self, event):
        k = event.keysym

        if k == 'plus':
            self.renderer.scale *= 1.1
        elif k == 'minus':
            self.renderer.scale /= 1.1
    
        elif k == 'space':
            Image.fromarray(self.renderer.img_mat).save('img1.png')
        elif k == '1':
            self.color[255,0,0]
        elif k == '2':
            self.color[0,255,0]
        elif k == '3':
            self.color[0,0,255]
        elif k =='Up':
             self.renderer.ty += 0.02
        elif k =='Down':
             self.renderer.ty -= 0.02
        elif k == 'Left':
             self.renderer.tx += 0.02
        elif k == 'Right':
             self.renderer.tx -= 0.02
        elif k == 'z':
             self.renderer.tz -= 0.02
        elif k == 'x':
             self.renderer.tz += 0.02
        elif k == 'q':
             self.renderer.alpha += 0.02
        elif k == 'r':
            self.renderer.betta += 0.02
        elif k == 't':
            self.renderer.gamma -= 0.02
        
        elif k == 'p':
            self.renderer.persp = not self.renderer.persp   

        else:
            return
        

        self.render()
        return 'break'

    def render(self):
        self.renderer.render(self.scene)
        self.full_image = Image.fromarray(self.renderer.img_mat)
        self._refit()

    def _refit(self):
        # Если ещё не отрендерилось, пропускаем
        if self.full_image is None: return
        # Ширина и высота области для рисования
        ww = self.canvas.winfo_width()
        wh = self.canvas.winfo_height()
        # Если вдруг сделали область слишком маленькой
        if ww < 10 or wh < 10: return
        # Вписать с сохранением пропорций
        s = min(ww / self.renderer.w, wh / self.renderer.h)
        dw = max(1, int(self.renderer.w * s))
        dh = max(1, int(self.renderer.h * s))
        disp = self.full_image.resize((dw, dh), Image.BILINEAR)
        # Очень важно сохранить ImageTk.PhotoImage(disp) в поле класса
        # Если оно будет локальным, то удалится после выхода сборщиком мусора
        self.photo = ImageTk.PhotoImage(disp)
        self.canvas.delete('all')
        self.canvas.create_image(ww // 2, wh // 2, image=self.photo)   

    # скопировать как есть
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    scene = Scene()
    renderer = Renderer(1000, 1000, 5000)
    renderer.render(scene)
    Image.fromarray(renderer.img_mat).save('img.png')
    App(scene, renderer, 500, 500).run()