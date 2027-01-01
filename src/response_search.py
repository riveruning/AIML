"""Short-horizon best response for a partner whose movements are predictable."""
import rl_rollout_planner as rp
import kitchen_core as kc


def targets(s,r):
    g=s.geo
    p=g.cell_to_id[tuple(s.pos[r])]
    inv=s.inv[r]
    o=s.objects
    timers=s.pot_timers
    out=[]
    def nearest(cells):
        if cells:
            c=min(cells,key=lambda c:g.dist_to_wall_py[c][p])
            if g.dist_to_wall_py[c][p]<kc.INF:
                out.append(c)
    if inv==9:
        nearest(g.goals)
    elif inv==1:
        if s.rem>22:
            nearest(g.onion_piles)
            # Leave bridge onions for the side with a shorter trip to a pot.
            nearest([c for c in g.counters if o[c[1]][c[0]]==3 and
                     (c not in g.bridge_set or g.bridge_geom[c][p][1])])
        if any(timers[y][x]<=21 for x,y in g.pots):
            nearest(g.plate_piles)
            nearest([c for c in g.counters if o[c[1]][c[0]]==5])
        nearest([c for c in g.counters if o[c[1]][c[0]]==9])
    if inv in (3,5):
        # Stage an onion at a pot about to be emptied by a partner.
        for c in g.pots:
            t=timers[c[1]][c[0]]
            if (t>20)==(inv==3) or (inv==3 and t<=8 and s.inv[1-r]==5):
                out.append(c)
        if inv==3 and not out and s.rem>26:
            out.append(min(g.pots,key=lambda c:timers[c[1]][c[0]]))
        if inv==3 and g.bridge_counters:
            # Price both legs of a relay, including the receiving player's walk.
            choices = [c for c in g.bridge_counters if o[c[1]][c[0]]==2
                       and not g.bridge_geom[c][p][1] and g.dist_to_wall_py[c][p]<=5]
            if choices:
                out.append(min(choices,key=lambda c:g.dist_to_wall_py[c][p]+1.6*g.bridge_geom[c][p][6]))
        if not out or (inv==3 and s.rem<=22):
            nearest([c for c in g.counters if o[c[1]][c[0]]==2])
    return out or [None]


def progress(s):
    # Score conserved progress on each soup. Extra loose ingredients alone
    # are not worth more than putting the third onion in a pot.
    g=s.geo
    values=[s.pot_timers[y][x] for x,y in g.pots]
    soon=min(values)
    score=0.
    for t in values:
        if t>20:
            if s.rem>22:
                score+=(23-t)*4.25
        elif s.rem>=t+3:
            score+=13.4+0.19*(20-t)
    for i,inv in enumerate(s.inv):
        u=g.cell_to_id[tuple(s.pos[i])]
        if inv==9:
            score+=18.9-0.18*g.d_X_py[u]
        elif inv==3 and s.rem>22:
            score+=2.05-0.16*g.d_P_py[u] if max(values)>20 else 0.5
        elif inv==5:
            if soon<=20:
                score+=1.55-0.12*g.d_P_py[u]-0.09*max(0,soon-8)
            else:
                score-=0.6
        else:
            score-=0.14*(min(g.d_B_py[u],g.d_O_py[u]) if soon<=15 else g.d_O_py[u])
    if s.inv==[5,5]:
        score-=2.4
    return score


def route(sim,r,prior,width=11,horizon=44,delivery=False):
    g=sim.geo
    o=1-r
    # Bridge credit is constant between counter interactions.
    bridge_weights = [(x,y,max(0,2.3-0.25*g.counter_side_dP[(x,y),0]))
                      for x,y in g.bridge_counters]
    def stock(board):
        return sum(w for x,y,w in bridge_weights if board[y][x] == 3)
    beam=[(sim,None,0.,(),None,tuple(map(tuple,sim.objects)),stock(sim.objects))]
    best=()
    for t in range(min(horizon,sim.rem)):
        rows=[]
        seen=set()
        for s,task,score,path,last,board,credit in beam:
            p,q=tuple(s.pos[r]),tuple(s.pos[o])
            pred=rp._fast_greedy_action(s.get_obs(),o,g,delivery)
            # Drop a commitment if the partner took our item or filled the pot.
            if task:
                x,y=task
                obj=s.objects[y][x]
                if ((obj==8 and s.pot_timers[y][x]>20 and s.inv[r]!=3)
                        or (obj==8 and s.inv[r]==3 and s.pot_timers[y][x]<=20 and s.inv[o]!=5)
                        or (obj!=8 and obj!=7 and (obj==2)==(s.inv[r]==1))):
                    task=None
            choices=[task] if task else targets(s,r)
            for target in choices:
                if target:
                    x,y=target
                    want=(s.objects[y][x]!=8 or s.pot_timers[y][x]==0 or s.pot_timers[y][x]>20)
                    a,_=g.step_toward(p,s.dir[r],q,last,target,want_interact=want,
                                     my_inv=s.inv[r],other_inv=s.inv[o],role=r,is_cross=True)
                else:
                    a=4
                # Give a moving partner the contested square when possible.
                if pred<4 and a<4:
                    dx,dy=kc.DIRS[pred]
                    ax,ay=kc.DIRS[a]
                    if (p[0]+ax,p[1]+ay)==(q[0]+dx,q[1]+dy):
                        a=4
                ns=s.clone(search=True)
                served=ns.step(a,pred) if r==0 else ns.step(pred,a)
                next_task=None if a==5 or target is None or (not want and a==4 and t%4==3) else target
                # The step number and layout are identical across this beam.
                # The counter grid is immutable until a pickup/drop.
                nb = board if ns.objects is s.objects else tuple(map(tuple,ns.objects))
                k=(tuple(ns.pos[0]),tuple(ns.pos[1]),*ns.dir,*ns.inv,nb,
                   tuple(ns.pot_timers[y][x] for x,y in g.pots),next_task)
                if k in seen:
                    continue
                seen.add(k)
                gain=score+served*(20+0.04*(horizon-t))
                if t==0 and target==prior:
                    gain+=0.22
                if any(ns.pot_timers[y][x]==0 for x,y in g.pots):
                    gain-=0.065
                if a<4 and ns.pos[r]==s.pos[r] and ns.dir[r]==s.dir[r]:
                    gain-=0.12
                new_credit = credit if nb is board else stock(nb)
                pot=progress(ns)+new_credit
                advance=gain+pot
                if next_task and ns.rem:
                    u=g.cell_to_id[tuple(ns.pos[r])]
                    advance-=0.09*g.dist_to_wall_py[next_task][u]
                if ns.rem==0:
                    advance=gain
                rows.append((advance,ns,next_task,gain,path+((s,a),),q,nb,new_credit))
        rows.sort(key=lambda item:item[0],reverse=True)
        beam=[row[1:] for row in rows[:width]]
        best=beam[0][3]
    return tuple((s.state_key(),a) for s,a in best)
