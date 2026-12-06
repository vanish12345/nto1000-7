#!/usr/bin/env python3
"""Обследование учебного макета в Gazebo. Запуск: python3 mission.py."""
import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn

import numpy as np

# Веб-процесс получает данные от ноды через её подписку на /insulators.
if '--fly' in sys.argv:
    import cv2
    from cv_bridge import CvBridge
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from rosgraph_msgs.msg import Clock
    import tf2_ros
    bridge=CvBridge()

from clover_sim import create_service
from generate_world import configure_console
from vision import Survey, project, rotation

ROOT=Path(__file__).resolve().parent
HEIGHT=2.05
FRAME='aruco_map' if os.environ.get('ROS_VERSION')=='1' else os.environ.get('CLOVER_MAP_FRAME','map')
ROS1=os.environ.get('ROS_VERSION')=='1'


def seconds(stamp):
    return stamp.to_sec() if ROS1 else stamp.sec+stamp.nanosec*1e-9


def read_markers():
    result={}
    for line in (ROOT/'aruco_map.txt').read_text(encoding='utf-8').splitlines():
        if line and not line.startswith('#'):
            i,size,x,y,*_=map(float,line.split())
            result[int(i)]=(size,x,y)
    return result


class Drone:
    def __init__(self):
        self.data={}
        self.clock=0.
        self.clock_seen=0.
        self.received=[]
        self.subs=[]
        if ROS1:
            import rospy
            from clover.srv import Navigate, GetTelemetry
            from mavros_msgs.srv import CommandLong
            from std_srvs.srv import Trigger
            rospy.init_node('lep_mission',disable_signals=True)
            self.tf=tf2_ros.Buffer()
            self.listener=tf2_ros.TransformListener(self.tf)
            self.navigate=rospy.ServiceProxy('navigate',Navigate)
            self.telemetry=rospy.ServiceProxy('get_telemetry',GetTelemetry)
            self.landing=rospy.ServiceProxy('land',Trigger)
            self.force=rospy.ServiceProxy('/mavros/cmd/command',CommandLong)
            self.pub=rospy.Publisher('/insulators',String,queue_size=1,latch=True)
            def subscribe(topic,typ,cb):
                self.subs.append(rospy.Subscriber(topic,typ,cb,queue_size=1,buff_size=4000000))
        else:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
            from rclpy.parameter import Parameter
            from clover2 import Clover2
            self.api=Clover2('lep_pilot')
            if not rclpy.ok():
                rclpy.init()
            self.node=rclpy.create_node('lep_mission',parameter_overrides=[
                Parameter('use_sim_time',Parameter.Type.BOOL,True)])
            self.tf=tf2_ros.Buffer()
            self.listener=tf2_ros.TransformListener(self.tf,self.node)
            latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub=self.node.create_publisher(String,'/insulators',latched)
            def subscribe(topic,typ,cb):
                self.subs.append(self.node.create_subscription(typ,topic,cb,
                                 latched if topic=='/insulators' else qos_profile_sensor_data))
        def tick(msg):
            now=seconds(msg.clock)
            if now!=self.clock:
                self.clock=now
                self.clock_seen=time.monotonic()
        subscribe('/clock',Clock,tick)
        subscribe('/insulators',String,self.receive)
        for cam in ('main','front'):
            prefix='/'+cam+'_camera'+('' if ROS1 else '/camera')+'/'
            for field,typ in [('image_raw',Image),('camera_info',CameraInfo)]:
                def save(msg,key=(cam,field)):
                    if key[1]=='image_raw':
                        self.data[key]=(self.data.get(key,())+(msg,))[-5:]
                    else:
                        self.data[key]=msg
                subscribe(prefix+field,typ,save)
        if not ROS1:
            from rclpy.executors import SingleThreadedExecutor
            self.executor=SingleThreadedExecutor()
            self.executor.add_node(self.node)
            threading.Thread(target=self.executor.spin,daemon=True).start()

    def receive(self,msg):
        self.received=json.loads(msg.data)['insulators']

    def publish(self,rows):
        msg=String()
        msg.data=json.dumps({'frame_id':'aruco_map','insulators':rows},ensure_ascii=False)
        self.pub.publish(msg)

    def transform(self,target,source,stamp):
        if not ROS1:
            from rclpy.time import Time
            stamp=Time.from_msg(stamp)
        t=self.tf.lookup_transform(target,source,stamp).transform
        return np.array([t.translation.x,t.translation.y,t.translation.z]),rotation(t.rotation)

    def camera(self,name,target):
        info=self.data[(name,'camera_info')]
        K=np.array(info.K if ROS1 else info.k).reshape(3,3)
        if min(K[0,0],K[1,1])<=0:
            raise ValueError('Нет калибровки '+name)
        # Трансформация нередко приходит чуть позже соответствующего кадра.
        for img in reversed(self.data[(name,'image_raw')]):
            age=self.clock-seconds(img.header.stamp)
            if not -.1<=age<1.0 or img.header.frame_id!=info.header.frame_id:
                continue
            if (info.width,info.height)!=(img.width,img.height):
                raise ValueError('Размеры кадра и калибровки различаются')
            try:
                tf=self.transform(target,img.header.frame_id,img.header.stamp)
                return img,K,tf
            except tf2_ros.TransformException:
                continue
        raise ValueError('Ожидание кадра и TF '+name)

    def position(self):
        p=self.telemetry(frame_id=FRAME) if ROS1 else self.api.get_position(FRAME)
        values=np.array([p.x,p.y,p.z,p.yaw])
        if not np.all(np.isfinite(values)):
            raise ValueError('Нет положения в системе карты')
        return values

    def go(self,x,y,z,yaw,up=False):
        frame=('body' if ROS1 else 'base_link') if up else FRAME
        if ROS1:
            result=self.navigate(x=x,y=y,z=z,yaw=yaw,speed=.65,frame_id=frame,auto_arm=up)
            if not result.success:
                raise RuntimeError(result.message)
        else:
            self.goal=self.api.navigate(frame_id=frame,x=x,y=y,z=z,yaw=yaw,speed=.65)

    def armed(self):
        return self.telemetry(frame_id='body').armed if ROS1 else self.api.is_armed()

    def land(self):
        if ROS1:
            result=self.landing()
            if not result.success:
                raise RuntimeError(result.message)
        else:
            self.cancel_goal()
            self.api.land()

    def cancel_goal(self):
        goal=getattr(self,'goal',None)
        if goal:
            try:
                goal.cancel()
            except Exception:
                pass
            self.goal=None

    def kill(self):
        if ROS1:
            # MAV_CMD_COMPONENT_ARM_DISARM, принудительный дизарм симулятора.
            result=self.force(broadcast=False,command=400,confirmation=0,param1=0,param2=21196,
                              param3=0,param4=0,param5=0,param6=0,param7=0)
            if not result.success:
                raise RuntimeError('Симулятор отклонил дизарм')
        else:
            self.api.disarm()
            self.cancel_goal()


class Mission:
    def __init__(self,drone):
        self.d=drone
        self.lock=threading.RLock()
        self.busy=False
        self.action=''
        self.air=False
        self.status='Готов к запуску'
        self.survey=Survey()
        self.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_1000)
        self.markers=read_markers()

    def check(self):
        if self.action:
            raise InterruptedError(self.action)
        if time.monotonic()-self.d.clock_seen>3:
            raise RuntimeError('Нет хода часов Gazebo')

    def lower(self):
        img,K,tf=self.d.camera('main',FRAME)
        stamp=seconds(img.header.stamp)
        if stamp==self.lower_stamp:
            return
        self.lower_stamp=stamp
        gray=bridge.imgmsg_to_cv2(img,'mono8')
        if hasattr(cv2.aruco,'ArucoDetector'):
            corners,ids,_=cv2.aruco.ArucoDetector(self.dictionary).detectMarkers(gray)
        else:
            corners,ids,_=cv2.aruco.detectMarkers(gray,self.dictionary)
        if ids is None:
            return
        for uv,i in zip(corners,ids.ravel()):
            if int(i) not in self.markers:
                continue
            size,x,y=self.markers[int(i)]
            r=size/2
            pts=[[x-r,y+r,0],[x+r,y+r,0],[x+r,y-r,0],[x-r,y-r,0]]
            expected,depth=project(pts,tf,K)
            if min(depth)>.02 and np.max(np.linalg.norm(expected-uv.reshape(4,2),axis=1))<max(7.,K[0,0]*.10/min(depth)):
                self.marker_time=time.monotonic()
                return

    def sample(self):
        self.check()
        try:
            self.lower()
            if time.monotonic()-self.marker_time>1.5:
                return
            img,K,tf=self.d.camera('front',FRAME)
            stamp=seconds(img.header.stamp)
            if stamp==self.front_stamp:
                return
            self.front_stamp=stamp
            self.survey.observe(bridge.imgmsg_to_cv2(img,'bgr8'),tf,K)
            rows=self.survey.records()
            if rows!=self.last:
                self.d.publish(rows)
                self.last=rows
        except (tf2_ros.TransformException,KeyError,ValueError):
            return

    def move(self,x,y,z,yaw):
        self.check()
        with self.lock:
            self.check()
            self.d.go(float(x),float(y),z,yaw)
        deadline=time.monotonic()+80
        settled=0
        while time.monotonic()<deadline:
            self.sample()
            if time.monotonic()-self.marker_time>6:
                raise RuntimeError('Нижняя камера потеряла карту ArUco')
            p=self.d.position()
            angle=math.atan2(math.sin(p[3]-yaw),math.cos(p[3]-yaw))
            settled=settled+1 if np.linalg.norm(p[:3]-[x,y,z])<.16 and abs(angle)<.12 else 0
            if settled>=4:
                return
            time.sleep(.10)
        raise RuntimeError('Коптер не достиг точки')

    def scan(self):
        # Вся сетка и направления определены до наблюдения. Seed и эталон не нужны.
        grid=[(0,0)]+[(x,y) for row,y in enumerate((-5.7,0.,5.7))
                       for x in ((-5.7,0.,5.7) if row%2==0 else (5.7,0.,-5.7)) if (x,y)!=(0,0)]
        grid.extend((x,y) for y in (-3.,3.) for x in (-3.,3.))
        for x,y in grid:
            for k in range(8):
                self.move(x,y,HEIGHT,k*math.pi/4)
                good=[t for t in self.survey.towers if len(t['samples'])>=2]
                if len(good)==3:
                    return good
        return [t for t in self.survey.towers if len(t['samples'])>=2]

    def inspect(self,towers):
        if not towers:
            return
        # Нормаль таблички первой опоры направлена к началу линии.
        n=np.mean([t['n'] for t in towers],axis=0)
        for tower in sorted(towers,key=lambda t:-np.dot(t['xy'],n)):
            self.status='Осмотр опоры '+str(tower['id'])
            xy=tower['xy'].copy()
            front=tower['n']
            right=np.array([-front[1],front[0]])
            cm,K,_=self.d.camera('front',FRAME)
            # Табличка ниже камеры. Для узкого поля зрения отходим дальше.
            back=max(2.9,(HEIGHT-.50)*K[1,1]/max(1.,cm.height-K[1,2]-15))
            views=[]
            for face in (1,-1):
                for side in (.45,-.45,.8,-.8,0):
                    eye=xy+back*(face*front+side*right)
                    if np.all(abs(eye)<=6.05):
                        views.append(eye)
            if not views:
                views=[np.clip(xy+3*front,-5.95,5.95),np.clip(xy-3*front,-5.95,5.95)]
            for eye in views:
                heading=math.atan2(xy[1]-eye[1],xy[0]-eye[0])
                self.move(*eye,HEIGHT,heading)
                if sum(r['tower']==tower['id'] for r in self.survey.records())==4:
                    break

    def finish_landing(self):
        end=time.monotonic()+45
        while time.monotonic()<end:
            if not self.d.armed():
                return
            time.sleep(.25)
        raise RuntimeError('Дизарм после посадки не подтверждён')

    def fly(self):
        try:
            self.survey=Survey()
            self.last=[]
            self.d.publish([])
            self.front_stamp=self.lower_stamp=-1
            self.marker_time=-1e9
            until=time.monotonic()+8
            while self.d.clock_seen==0 and time.monotonic()<until and not self.action:
                time.sleep(.1)
            self.check()
            # Обе пары топиков и два реальных оптических TF обязательны до взлёта.
            end=time.monotonic()+6
            while True:
                self.check()
                try:
                    _,_,down=self.d.camera('main','base_link')
                    _,_,front=self.d.camera('front','base_link')
                    if down[1][2,2]>-.65 or front[1][0,2]<.65:
                        raise ValueError('Проверьте направления оптических осей камер')
                    break
                except (KeyError,ValueError,tf2_ros.TransformException):
                    if time.monotonic()>end:
                        raise RuntimeError('Проверьте оба image_raw, camera_info и TF камер')
                    time.sleep(.1)
            if self.d.armed():
                raise RuntimeError('Начинайте с посаженного и разоружённого коптера')
            try:
                home=self.d.position()[:2]
            except Exception:
                home=None
            with self.lock:
                self.check()
                self.air=True
                self.status='Взлёт и поиск меток'
                self.d.go(0.,0.,HEIGHT,float('nan'),up=True)
            end=time.monotonic()+28
            while time.monotonic()<end:
                self.sample()
                if time.monotonic()-self.marker_time<1:
                    p=self.d.position()
                    if p[2]>HEIGHT-.18:
                        if home is None:
                            home=p[:2].copy()
                        break
                time.sleep(.12)
            else:
                raise RuntimeError('После вертикального взлёта карта не подтверждена')
            self.status='Поиск трёх опор'
            self.inspect(self.scan())
            self.status='Возврат на старт'
            self.move(*home,HEIGHT,0.)
            with self.lock:
                self.check()
                self.action='land'
                self.status='Посадка'
                self.d.land()
            self.finish_landing()
            if self.action=='land':
                self.status='На старте. Найдено {}/12'.format(len(self.survey.records()))
        except Exception as exc:
            with self.lock:
                if not self.action and self.air:
                    self.action='land'
                    self.status='Ошибка: '+str(exc)+'. Посадка'
                    try:
                        self.d.land()
                    except Exception as land_error:
                        self.status+=': '+str(land_error)
                elif not self.action:
                    self.status=str(exc)
            if self.air:
                try:
                    self.finish_landing()
                except Exception as err:
                    self.status+=' / '+str(err)
        finally:
            with self.lock:
                self.busy=False
                # После тайм-аута оператор по-прежнему может остановить моторы.
                try:
                    self.air=self.air and self.d.armed()
                except Exception:
                    pass

    def command(self,cmd):
        with self.lock:
            if cmd=='start':
                if self.busy or self.air:
                    return False
                self.busy=True
                self.action=''
                self.status='Проверка камер'
                threading.Thread(target=self.fly,daemon=True).start()
                return True
            if cmd not in ('stop','kill') or not (self.busy or self.air):
                return False
            if self.action=='kill' or (cmd=='stop' and self.action in ('stop','land')):
                return False
            self.action=cmd
            self.status='Прервано: посадка' if cmd=='stop' else 'Прервано: дизарм'
            if self.air:
                try:
                    if cmd=='stop':
                        self.d.land()
                    else:
                        self.d.kill()
                    if not self.busy:
                        self.air=self.d.armed()
                except Exception as err:
                    self.action='error'
                    self.status='Команда не подтверждена: '+str(err)
                    return False
            return True


def read_wires():
    files=list((ROOT/'runs').glob('*/line.sdf'))
    if not files:
        return []
    model=ET.parse(str(max(files,key=lambda f:f.stat().st_mtime))).getroot()
    wires=[]
    for link in model.findall('model/link'):
        if not link.get('name','').startswith('span_'):
            continue
        for v in link.findall('visual'):
            x,y,z,roll,pitch,yaw=map(float,v.findtext('pose').split())
            half=float(v.findtext('geometry/cylinder/length'))*.5*math.sin(pitch)
            dx,dy=half*math.cos(yaw),half*math.sin(yaw)
            wires.append([x-dx,y-dy,x+dx,y+dy])
    return wires


class Control:
    def __init__(self):
        self.lock=threading.Lock()
        self.process=None
        self.busy=False
        self.air=False
        self.status='Готов к запуску'
        self.rows=[]
        self.markers=read_markers()
        self.wires=read_wires()

    def listen(self,proc):
        last_message=False
        for line in proc.stdout:
            if not line.startswith('LEP '):
                print(line,end='',flush=True)
                continue
            data=json.loads(line[4:])
            with self.lock:
                if self.process is not proc:
                    continue
                self.status=data['status']
                self.air=data['air']
                self.rows=data['rows']
                last_message=data['done']
                self.busy=not last_message
        rc=proc.wait()
        with self.lock:
            if self.process is not proc:
                return
            self.busy=False
            self.process=None
            if rc or not last_message:
                self.status='Нода завершилась с ошибкой. См. терминал.'

    def command(self,cmd):
        with self.lock:
            if cmd=='start':
                if self.busy or self.air:
                    return False
                if self.process:
                    # После посадки ROS продолжает отдавать последнее сообщение.
                    # Закрываем предыдущую ноду только перед новым стартом.
                    self.process.stdin.close()
                    self.process.wait(timeout=5)
                self.wires=read_wires()
                self.process=subprocess.Popen([sys.executable,'-u',str(ROOT/'mission.py'),'--fly'],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding='utf-8',start_new_session=True)
                self.busy=True
                self.rows=[]
                self.status='Запуск mission.py'
                print(' '.join(self.process.args),flush=True)
                threading.Thread(target=self.listen,args=(self.process,),daemon=True).start()
                return True
            if not self.process or cmd not in ('stop','kill'):
                return False
            try:
                self.process.stdin.write(cmd+'\n')
                self.process.stdin.flush()
                return True
            except (OSError,ValueError):
                return False


def worker():
    flight=Mission(Drone())
    flight.command('start')
    closed=threading.Event()
    def buttons():
        for line in sys.stdin:
            flight.command(line.strip())
        closed.set()
        if flight.busy:
            flight.command('stop')
    threading.Thread(target=buttons,daemon=True).start()
    # Интерфейс получает строки именно из ROS-подписки на /insulators.
    last=None
    while True:
        done=not flight.busy and not flight.air
        state=dict(status=flight.status,air=flight.air,rows=flight.d.received,done=done)
        if state!=last and not closed.is_set():
            try:
                print('LEP '+json.dumps(state),flush=True)
            except BrokenPipeError:
                closed.set()
                if flight.busy:
                    flight.command('stop')
            last=state
        if done and closed.wait(.25):
            break
        if not done:
            time.sleep(.15)


class Server(ThreadingMixIn,HTTPServer):
    daemon_threads=True


def serve(mission):
    class Page(BaseHTTPRequestHandler):
        def answer(self,status,data,mime):
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path=='/':
                self.answer(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
            elif self.path=='/state':
                data=dict(status=mission.status,busy=mission.busy,air=mission.air,rows=mission.rows,wires=mission.wires,
                          markers=list(mission.markers.values()))
                self.answer(200,json.dumps(data,ensure_ascii=False).encode(),'application/json; charset=utf-8')
            else:
                self.send_error(404)

        def do_POST(self):
            # Кнопки открываются в браузере этой виртуальной машины.
            if self.headers.get('Origin') not in ('http://127.0.0.1:8088','http://localhost:8088') or self.path not in ('/start','/stop','/kill'):
                self.send_error(403)
                return
            ok=mission.command(self.path[1:])
            self.answer(200 if ok else 409,b'{}','application/json')

        def log_message(self,*args):
            pass
    with Server(('127.0.0.1',8088),Page) as server:
        print('mission.py | http://127.0.0.1:8088 | /insulators',flush=True)
        server.serve_forever()


if __name__=='__main__':
    configure_console()
    backend='ros1' if ROS1 else 'ros2'
    if not create_service(backend):
        raise SystemExit('Сначала запустите Gazebo с макетом: bash run.sh --seed 42')
    if ROS1:
        import rospy
        if not rospy.get_param('/use_sim_time',False):
            raise SystemExit('Для этой миссии нужен симулятор с /use_sim_time')
    if '--fly' in sys.argv:
        worker()
    else:
        serve(Control())
