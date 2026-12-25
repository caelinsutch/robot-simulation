// Coordinates are in metres in the moving tray frame. Keep the liner,
// contact shadows and wear registered as the tray slides or rotates.
uniform mat4 trayPose;
vec3 traySpace(){
    return transpose(mat3(trayPose))*(P-trayPose[3].xyz);
}
float trayRadius(vec2 p){
    vec2 q=abs(p)-.110;
    return length(max(q,0.))+min(max(q.x,q.y),0.);
}
void leather(inout float height){
    vec2 p=traySpace().xy;
    float r=trayRadius(p);
    float px=max(.00004,.52*length(fwidth(p)));
    // Follow a rounded square 5 mm inside the cut edge. Four equal
    // stitch counts make the thread continuous through all four curves.
    vec2 q=abs(p)-.110;
    float path=min(abs(p.x),abs(p.y));
    float halfArc=.009*3.14159265*.25;
    if(min(q.x,q.y)>0.)path=.110+.009*atan(min(q.x,q.y),max(q.x,q.y));
    float pitch=(.110+halfArc)/33.;
    float s=fract(path/pitch)-.5;
    float across=r-.009;
    float hole=length(vec2((.5-abs(s))*pitch,across));
    float cut=1.-smoothstep(.00012,.00046+px,hole);
    float stitch=length(vec2(max(abs(s*pitch)-.00104,0.),across+s*.00025));
    float thread=(1.-smoothstep(max(0.,.00034-px),.00034+px,stitch))*min(1.,.00038/px);
    float groove=exp(-abs(across)*1300.);
    float dye=paperNoise(p*64.)+.62*paperNoise(p*152.);
    float pebble=grain3(vec3(p*1090.,7.))*(1.-smoothstep(.00031,.0012,px));
    float tooth=grain3(vec3(p*3520.,4.))*(1.-smoothstep(.0001,.00048,px));
    float edge=smoothstep(.0117,.0139,r);
    float bruise=exp(-abs(r-.0059)*2600.);
    base*=1.+.16*dye+.24*pebble+.23*tooth-.34*groove-.19*bruise-.32*edge;
    base=mix(base,vec3(.013,.009,.004),cut*.78);
    base=mix(base,vec3(.5,.43,.29)*(.87+.18*cos(20.*s)),thread);
    height=.000086*pebble+.000041*tooth-.00015*groove-.00010*cut+.000255*thread-.00005*bruise;
    float stain=textureLod(cover,p/.25+.5,0.).r;
    float trace=1.-exp(-stain*820.);
    base*=exp(-vec3(.24,.58,.77)*trace*(1.+.36*dye));
    rough=mix(41.+18.*dye+46.*edge,23.,trace);
}
float trayOcclusion(){
    vec3 local=traySpace();
    float r=trayRadius(local.xy);
    float shade=1.;
    if(material==-9){
        float wall=max(0.,.015-r);
        shade*=1.-.43*exp(-wall*73.)-.37*exp(-wall*377.);
    }else if(material==-8&&r<.017){
        shade*=1.-.39*exp(-abs(local.z-.01)*211.);
    }else if(material==2||material==16){
        float plane=dot(n,trayPose[2].xyz);
        float gap=abs(local.z+.010);
        float dist=max(0.,r-.023);
        if(plane>.55&&gap<.126)
            shade*=1.-smoothstep(.55,.95,plane)*(.67*exp(-gap*108.-dist*195.)+.29*exp(-gap*36.-dist*44.));
    }
    // Soft shadow of the actual block, including the transition from
    // the worktop through the rim and onto the lining.
    vec3 b=transpose(mat3(cubePose))*(P-cubePose[3].xyz);
    float d=length(max(abs(b)-vec3(.025),0.));
    float facing=smoothstep(.0,.022,dot(n,cubePose[3].xyz-P));
    return shade*(1.-facing*(.58*exp(-d*295.)+.32*exp(-d*65.)));
}
