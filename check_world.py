#!/usr/bin/env python3
"""Check a generated standalone world's geometry against its reference JSON."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from generate_world import (MODELS, SOCKETS, STATES, configure_console, segment_distance_xy,
                            tower_distance_xy)


def distance(a,b):
    return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))


def check(world, truth):
    def near(a,b):
        assert distance(a,b)<1e-7, (a,b)
    def pose(node):
        return tuple(map(float,node.findtext('pose').split()))
    def inside(x,y):
        polygon=truth['map_boundary_xy']
        for (a,b),(c,d) in zip(polygon,polygon[1:]+polygon[:1]):
            assert (c-a)*(y-b)-(d-b)*(x-a)>-1e-8, (x,y)
    world=world.find('world')
    zone = truth.get('takeoff_zone')
    if zone is not None:
        start = zone['center_xy']
        radius = zone['radius_m']
        assert len(start) == 2 and all(math.isfinite(v) for v in start)
        assert math.isfinite(radius) and radius > 0
    includes={e.findtext('name'):e for e in world.findall('include')}
    assert len(includes)==16 and len(truth['towers'])==3
    counts=set()
    bottoms=[]
    centers=[]
    for i,t in enumerate(truth['towers'],1):
        name=t['id']
        base=includes[name]
        assert base.findtext('uri')=='model://lep_tower'
        x,y,z,_,_,yaw=pose(base)
        if zone is not None:
            assert tower_distance_xy(start, (x, y), yaw) >= radius - 1e-8, (name, 'опора в зоне взлёта')
        near((x,y,z),t['base_center'])
        centers.append((x,y))
        c,s=math.cos(yaw),math.sin(yaw)
        near(t['front_normal'],(s,-c,0))
        for dx in (-.655,.655):
            for dy in (-.305,.305):
                inside(x+dx*c-dy*s,y+dx*s+dy*c)
        assert len(t['insulators'])==4
        row=[]
        for k,(item,(offset,height)) in enumerate(zip(t['insulators'],SOCKETS),1):
            assert item['position']==k
            inst=includes[item['id']]
            xyz=pose(inst)[:3]
            near(xyz,(x+c*offset,y+s*offset,height))
            near(xyz,item['mount_xyz'])
            point=(xyz[0],xyz[1],height-.15)
            near(point,item['wire_end_xyz'])
            row.append(point)
            col=inst.findtext('uri').split('_')[-1]
            assert item['color']==col and item['state']==STATES[col]
            counts.add(col)
        bottoms.append(row)
    assert counts==set(STATES)
    gaps=[distance(centers[i],centers[i+1]) for i in range(2)]
    total=distance(centers[0],centers[-1])
    assert min(gaps)>=1-1e-8 and 5-1e-8<=total<=10+1e-8 and abs(total-sum(gaps))<1e-8
    spans = [model for model in world.findall('model') if model.get('name', '').startswith('span_')]
    assert len(spans)==2 and len(truth['spans'])==2
    for i,span in enumerate(spans):
        wires=span.findall('link/visual')
        assert len(wires)==4 and span.get('name')==truth['spans'][i]['id']
        for k,wire in enumerate(wires):
            x,y,z,roll,pitch,yaw=pose(wire)
            half=float(wire.findtext('geometry/cylinder/length'))/2
            v=(math.cos(yaw)*math.sin(pitch),math.sin(yaw)*math.sin(pitch),math.cos(pitch))
            assert roll==0 and wire.get('name')==f'wire_{k+1}'
            first = (x-v[0]*half, y-v[1]*half, z-v[2]*half)
            last = (x+v[0]*half, y+v[1]*half, z+v[2]*half)
            near(first, bottoms[i][k])
            near(last, bottoms[i+1][k])
            if zone is not None:
                wire_radius = float(wire.findtext('geometry/cylinder/radius'))
                assert segment_distance_xy(start, first, last) >= radius + wire_radius - 1e-8, (
                    span.get('name'), wire.get('name'), 'провод в зоне взлёта')
    for inc in includes.values():
        asset=inc.findtext('uri').split('://')[1]
        assert (MODELS/asset/'model.sdf').is_file()


def check_flight(truth,rows):
    from itertools import permutations
    by_id={}
    for row in rows:
        group=by_id.setdefault(row['tower'],{})
        if row['position'] in group:
            raise ValueError('Повторилась пара ID + номер')
        group[row['position']]=row
    if len(by_id)!=3 or any(set(g)!={1,2,3,4} for g in by_id.values()):
        raise ValueError('Для полной проверки требуются 3 опоры по 4 изолятора')
    groups=list(by_id.values())
    def error(g,t):
        r=g[1]
        return math.hypot(r['x']-t['base_center'][0],r['y']-t['base_center'][1])
    order=min(permutations(truth['towers']),key=lambda ts:sum(error(g,t) for g,t in zip(groups,ts)))
    for group,tower in zip(groups,order):
        err=error(group,tower)
        print('ID {} → {}: {:.3f} м'.format(group[1]['tower'],tower['id'],err))
        if not math.isfinite(err) or err>.2:
            raise ValueError('Ошибка центра превышает допуск 0,2 м')
        for actual in tower['insulators']:
            r=group[actual['position']]
            if (r['x'],r['y'])!=(group[1]['x'],group[1]['y']):
                raise ValueError('Разные координаты одной опоры')
            if (r['color'],r['state'])!=(actual['color'],actual['state']):
                raise ValueError('Цвет или состояние не совпали с эталоном')
    print('Проверено 12 изоляторов.')


if __name__=='__main__':
    configure_console()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--flight',action='store_true',help='Сверить результат законченной миссии с эталоном')
    args=p.parse_args()
    d=args.directory
    truth = json.loads((d/'ground_truth.json').read_text(encoding='utf-8'))
    if args.flight:
        from urllib.request import urlopen
        with urlopen('http://127.0.0.1:8088/state',timeout=3) as reply:
            state=json.load(reply)
        if state['busy'] or state['air']:
            raise SystemExit('Дождитесь окончания миссии')
        try:
            check_flight(truth,state['rows'])
        except ValueError as err:
            raise SystemExit(str(err))
        raise SystemExit(0)
    check(ET.parse(d/'world.sdf').getroot(), truth)
    print('OK — 3 опоры, 12 изоляторов, 8 проводов, габариты поля, расстояния, цвета и нумерация.')
    if 'takeoff_zone' in truth:
        print('OK — опоры и провода расположены за пределами зоны взлёта и посадки.')
