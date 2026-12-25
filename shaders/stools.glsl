// Rest positions are measured from the centre of each turned seat.
uniform mat4 stoolPose[2];
void stoolFinish(inout float h){
    float r=length(rest.xy);
    float px=max(.00006,.5*length(fwidth(rest)));
    float patina=grain3(rest*45.)+.45*grain3(rest*266.);
    if(uv.x<1.){
        float bevel=smoothstep(.149,.171,r);
        float edge=exp(-abs(rest.z-.003)*250.);
        float groove=1.-smoothstep(.00035,.0013+px,abs(abs(rest.z-.002)-.003));
        groove*=smoothstep(.17,.172,r);
        // Flush end grain and a darker wedge in each through tenon.
        vec2 local=abs(rest.xy)-.084;
        float d=length(local);
        float peg=(1.-smoothstep(.011-px,.011+px,d))*step(.0,rest.z);
        float phase=dot(sign(rest.xy),vec2(.115,.17))+.27*floor(uv.x-rest.x*1.38+.5);
        float wedge=1.-smoothstep(.00055,.001+px,abs(local.x+(.24+phase)*local.y));
        float growth=cos(2580.*length(local+vec2(.006,.002+phase*.01))+patina)*(1.-smoothstep(.0004,.0016,px));
        vec3 plug=vec3(.29,.139,.054)*(1.+.23*growth+.26*patina)*(1.-.72*wedge);
        base*=vec3(1.28,.98,.69)*(1.+.22*bevel-.46*groove+.08*patina);
        base=mix(base,plug,peg);
        h+=.00016*patina-.00062*groove+.00019*peg;
        rough+=44.*(1.-bevel)+28.*edge;
    }else if(uv.x<3.){
        // Green lacquer rubbed away around the rail and the turned beads.
        float z=rest.z+.439;
        float rail=step(2.,uv.x);
        float wear=rail*smoothstep(.24,.52,patina)*(1.-smoothstep(.07,.14,min(abs(rest.x),abs(rest.y))));
        float end=exp(-abs(z-.39)*64.);
        wear+=end*smoothstep(.14,.47,patina);
        float collar=(1.-smoothstep(.007,.008+px,abs(z-.031)))*(1.-rail);
        vec3 paint=vec3(.024,.064,.048)*(1.+.34*patina);
        base=mix(paint,base,clamp(wear,0.,1.));
        base=mix(base,vec3(.36,.155,.035)*(.68+.52*patina),collar);
        base*=.64+.36*smoothstep(.016,.078,-rest.z);
        h+=.000095*patina-.00024*wear;
        rough=67.+88.*collar;
    }else{
        base=vec3(.012,.009,.006);
        rough=9.;
    }
}

float stoolShade(){
    float shade=1.;
    for(int i=0;i<2;i++){
        vec3 p=transpose(mat3(stoolPose[i]))*(P-stoolPose[i][3].xyz);
        if(dot(p,p)>.68)continue;
        float foot=length(vec3(abs(p.xy)-.137,p.z+.427));
        float contact=exp(-max(0.,foot-.012)*89.);
        float ambient=exp(-dot(p.xy,p.xy)*9.-abs(p.z+.439)*10.);
        float seat=exp(-max(0.,length(p.xy)-.17)*37.-max(0.,abs(p.z)-.016)*70.);
        shade*=1.-min(.88,.75*contact+.16*ambient+.74*seat);
    }
    return shade;
}
