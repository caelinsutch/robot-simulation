float grain3(vec3 p);
uniform float refrigeratorOpen;
uniform vec3 drinks[5];
float lineInk(float d,float halfWidth,float aa){
    return (1.-smoothstep(max(0.,halfWidth-aa),halfWidth+aa,abs(d)))*min(1.,halfWidth/aa);
}
uniform bool hobMirror;
float grease=0.;
void hobWear(inout float h){
    if(marks[2].w<=0.)return;
    vec2 p=(P.xy-vec2(2.23,2.54))*1000.;
    float px=max(.08,.5*length(fwidth(p)));
    float seed=marks[2].x*137.;
    float busy=marks[3].w;
    // Two smudges centered on the most-used touch controls.
    vec2 touch=p-vec2(5.*sin(seed),-196.+3.*cos(seed));
    if(p.y> -175.)touch=p-vec2(58.*sin(seed),-152.);
    touch=mat2(.94,.342,-.342,.94)*touch;
    float thumb=length(touch*vec2(.97,.69));
    float ridge=length(touch*vec2(.93,.65)+vec2(.76*sin(.4*touch.y),1.7));
    float oil=(1.-smoothstep(4.,10.,thumb))*(.57+.33*sin(13.*ridge)*(1.-smoothstep(.09,.39,px))+.34*paperNoise(p*.53));
    // A broken crescent where the pan was resting, with scattered oil droplets.
    vec2 pan=p-vec2(sin(seed)>0.?241.:-241.,-117.)+8.*vec2(cos(seed),sin(seed));
    float r=length(pan);
    float arc=lineInk(r-82.-paperNoise(p*.19),.75,px)*smoothstep(-.13,.31,paperNoise(p*.032+seed));
    vec2 st=p*.082+seed;
    vec2 cell=floor(st);
    vec2 center=vec2(grain(vec3(cell,4.)),grain(vec3(cell,12.)));
    float size=.23+1.55*pow(grain(vec3(cell,33.)),4.);
    float d=length((fract(st)-.22-.56*center)/.082);
    float drop=step(grain(vec3(cell,3.)),.68*exp(-abs(r-132.)*.021));
    float spot=drop*(1.-smoothstep(.48*size,size+.77*px,d))*min(1.,size/px);
    float wipe=paperNoise(vec2(length(p-vec2(40.*cos(seed),-389.))*.18,p.x*.004));
    grease=clamp(.87*oil+busy*(.61*arc+.71*spot+.67*(wipe+.5)*exp(-r*.006)),0.,1.);
    base+=vec3(.096,.069,.039)*grease;
    rough=mix(rough,31.,grease);
    h+=.00017*spot+.000019*grease;
}
float cooktop(){
    // Inlaid ceramic frit under the glass. Filter in physical millimetres.
    vec2 p=(P.xy-vec2(2.23,2.54))*1000.;
    float px=max(.08,.52*length(fwidth(p)));
    vec2 q=abs(p)-vec2(241.,117.);
    float radius=p.y<0.?(p.x<0.?105.:88.):(p.x<0.?82.:101.);
    float d=length(q);
    float mark=lineInk(d-radius,.77,px);
    if(radius>95.)mark+=.53*lineInk(d-radius*.72,.49,px);
    vec2 bars=abs(q);
    mark+=lineInk(min(bars.x,bars.y),.63,px)*(1.-smoothstep(9.-px,9.+px,max(bars.x,bars.y)));
    mark+=lineInk(d-radius-4.,.5,px)*(1.-smoothstep(14.-px,14.+px,min(bars.x,bars.y)));
    // Four pairs of zone indicators, a power pad and graduated touch slider.
    vec2 pad=p-vec2(0.,-196.);
    mark+=max(lineInk(length(pad)-10.,.96,px)*step(pad.y,7.),lineInk(pad.x,.97,px)*step(abs(pad.y-8.),6.));
    vec2 pair=abs(vec2(abs(p.x)-45.,p.y+113.))-vec2(10.,10.);
    mark+=lineInk(length(pair)-6.,.78,px);
    float x=abs(p.x);
    mark+=lineInk(mod(p.x+6.,12.)-6.,.87,px)*step(x,73.)*step(abs(p.y+152.),3.9+.04*p.x);
    mark+=lineInk(abs(p.x)-89.,5.,px)*step(abs(p.y+152.),.78);
    mark+=lineInk(p.x-89.,.84,px)*step(abs(p.y+152.),5.);
    return clamp(mark,0.,1.);
}
// Door UVs store closed XY in metres. Neither hinge nor slide changes Z.
float fingerOil=0.;
void coldSteel(inout float h){
    float x=(uv.x+2.266)*1000.;
    float z=P.z*1000.;
    bool pull=uv.y<2.080;
    bool vertical=pull&&z>655.;
    vec2 sheet=vec2(x+730.*(uv.y-2.123),z);
    if(vertical)sheet=sheet.yx;
    vec2 footprint=fwidth(sheet);
    float px=max(.06,.53*length(footprint));
    float fine=paperNoise(sheet*vec2(.014,2.09))*(1.-smoothstep(.12,.72,footprint.y));
    float brush=paperNoise(sheet*vec2(.042,.565))*(1.-smoothstep(.54,2.6,footprint.y));
    float band=paperNoise(sheet*vec2(.005,.124));
    float streak=.23*fine+.13*brush+.052*band;
    h=.000087*streak;
    base*=.78+streak;
    rough=103.+74.*brush;
    if(marks[2].w<=0.||uv.y>2.125||abs(x)>407.)return;
    bool ice=z<655.;
    vec2 key=floor(marks[2].xy*713.)+vec2(ice?0.:sign(x),ice?5.:0.);
    float phase=grain(vec3(key,4.));
    // Orient each grip across the pull. A hand leaves a few irregular
    // contacts, elongated in the direction of the final drag.
    vec2 q=ice?vec2(565.-z,x-320.*(phase-.5)):
               vec2(abs(x)-55.,z-1195.-283.*(phase-.5));
    vec2 p=q;
    if(!pull)q.x-=24.+23.*grain(vec3(key,6.));
    q.y+=q.x*(.4*phase-.2);
    float i=clamp(floor(q.y/19.+.5),-2.,1.);
    float r=grain(vec3(key,i+18.));
    q.y-=i*19.+4.*r;
    q.x+=4.*i*i-7.*r;
    float broken=paperNoise(.41*q+phase);
    float pad=length(q/vec2(12.+10.*r,8.))+.25*broken;
    float ridge=length(q*vec2(.71,1.)+vec2(3.,.8*sin(q.x*.41)));
    float touch=(1.-smoothstep(.23,1.15,pad))*(.7+.48*broken+
        .34*cos(12.6*ridge)*(1.-smoothstep(.11,.32,px)));
    float palm=exp(-dot(p/vec2(42.,83.),p/vec2(42.,83.)));
    float oilCloud=paperNoise(p*.039+phase);
    float wipe=paperNoise(vec2(.19*length(p+vec2(48.,-316.)),.009*p.x));
    fingerOil=clamp((.58+.42*phase)*marks[2].w*(touch+palm*(.31+.44*oilCloud))+
        marks[3].w*exp(-length(p)*.006)*(.31+.58*wipe+.24*oilCloud),0.,1.);
    // Match the 3.2 mm panel grid and the three cylindrical handle strips.
    vec2 cell=vec2(160.+x/3.2,z/3.2);
    if(pull){
        float around=ice?z-565.:x-sign(x)*55.;
        float front=(ice?2.062:2.061)-uv.y;
        float rail=ice?2.:(x<0.?0.:1.);
        cell=vec2(160.+(ice?x:z-1195.)/3.2,664.+48.*rail+atan(around,1000.*front)*5.092958);
    }
    fingerOil*=textureLod(cover,cell/vec2(textureSize(cover,0)),0.).r;
    base*=1.-.32*fingerOil;
    rough=mix(rough,32.,fingerOil);
}
void appliances(inout float height){
    if(material==22){
        coldSteel(height);
    }else if(material==25){
        rough=220.;
        float dust=paperNoise(P.xy*720.);
        float wipe=paperNoise(vec2(43.*P.x,360.*length(P.xy-vec2(2.16,2.13))));
        base*=1.35+.42*wipe+.09*dust;
        if(n.z>.9)base=mix(base,vec3(.54,.55,.52),cooktop());
        height=.000012*wipe;
        if(n.z>.9)hobWear(height);
    }else if(material==27){
        vec2 ring=uv+vec2(1.7,-.66);
        float grainLine=paperNoise(vec2(5.*uv.y,49.*length(ring)+1.7*paperNoise(uv*6.)));
        base*=.97+.15*sin(88.*length(ring)+3.*grainLine)*(1.-smoothstep(.01,.05,fwidth(uv.x)));
        base*=.87+.47*grainLine+.22*paperNoise(7.*uv);
        height=.000085*grainLine;
        rough=33.;
    }else if(material==28){
        // A lithographed citrus slice and lines of small print on aluminium.
        vec2 q=vec2(33.*uv.x,1000.*uv.y);
        vec3 dye=base;
        float aa=max(.12,length(fwidth(q))*.49);
        float band=q.y-1.+5.*sin(3.*uv.x+.37)+2.*cos(6.*uv.x);
        base=mix(dye,vec3(.82,.78,.65),smoothstep(-aa,aa,band));
        base=mix(base,dye,lineInk(band-3.,.55,aa));
        vec2 disk=q-vec2(-2.,24.);
        float rad=length(disk);
        float sector=abs(sin(4.*atan(disk.y,disk.x)+.44))*rad;
        float fruit=lineInk(rad-13.,.83,aa)+(1.-smoothstep(10.,11.,rad))*smoothstep(.8,1.7,sector);
        base=mix(base,dye,min(1.,fruit));
        vec2 leaf=(disk-vec2(11.,12.))*mat2(.866,-.5,.5,.866);
        base=mix(base,vec3(.07,.21,.136),1.-smoothstep(.87,1.,length(leaf/vec2(7.,2.6))));
        if(abs(q.x)<15. && abs(q.y+31.)<3.){
            base=mix(base,vec3(.82,.73,.56),.79*lineInk(mod(q.y,3.)-1.5,.54,aa)*smoothstep(.06,.33,fract(q.x*.71)));
        }
        if(abs(q.x)>69. && abs(q.x)<92. && abs(q.y)<27.){
            float printLine=lineInk(mod(q.y,4.)-2.,.49,aa);
            base=mix(base,vec3(.05),.71*printLine);
        }
        if(abs(q.y)>50.)base*=.74;
        rough=115.;
    }else if(material==29){
        if(uv.x<3.)return; // Refrigerator bins also use the grey enamel.
        float batch=floor((uv.x-3.9)*.5);
        float h=uv.x-4.-2.*batch;
        float px=max(.0001,length(fwidth(rest))*.56);
        float cloud=grain3(rest*34.+batch);
        float fire=grain3(rest*143.);
        float iron=smoothstep(.24,.46,grain3(rest*1150.))*(1.-smoothstep(.00054,.002,px));
        float wheel=sin(380.*h+5.*cloud)*(1.-smoothstep(.004,.018,fwidth(h)));
        float foot=1.-smoothstep(.062,.089,h+.027*cloud);
        float rim=smoothstep(.957,.995,h+.017*fire);
        float pool=exp(-abs(h-.936+.011*fire)*66.);
        float line=h+.018*cloud+.004*fire;
        vec3 oxide=batch==0.||batch==6.?vec3(.043,.118,.126):vec3(.21,.077,.026);
        float stripe=lineInk(line-.19,.009,max(.002,fwidth(line)*.54));
        if(mod(batch,3.)<.5)stripe+=lineInk(line-.233,.004,max(.002,fwidth(line)*.54));
        base*=1.+.24*cloud+.095*fire-.64*iron+.018*wheel-.32*pool;
        base=mix(base,oxide,clamp(.84*stripe+.5*rim,0.,1.));
        base=mix(base,vec3(.235,.122,.061)*(1.+.27*fire),foot);
        height=.00034*cloud+.000065*fire+.000014*wheel-.000028*iron;
        rough=mix(127.+32.*cloud,13.,foot);
    }else if(material==30){
        vec2 p=uv*1000.;
        float warp=paperNoise(p*vec2(.047,.019));
        float grainCoord=p.x+.032*p.y+3.7*warp;
        float vein=paperNoise(vec2(.68*grainCoord,.025*p.y));
        float fibres=paperNoise(vec2(3.8*grainCoord,.053*p.y))*(1.-smoothstep(.13,.58,fwidth(p.x)));
        float oil=1.-smoothstep(20.,77.,p.y+6.*warp);
        base*=vec3(1.,.965,.88)*(1.+.4*vein+.22*warp+.32*fibres-.22*oil);
        height=.000047*vein+.000015*fibres;
        rough=49.+31.*oil;
    }
}
vec3 coldLight(){
    // Opal strips along both reveals, plus the ceiling diffuser.
    if(refrigeratorOpen<.001)return vec3(0.);
    vec3 center=vec3(-2.266,2.6,1.33);
    vec3 a=abs(P-center);
    if(a.x>.62||a.y>.93||a.z>.76)return vec3(0.);
    float aperture=smoothstep(1.74,2.30,P.y)*(1.-smoothstep(.345,.405,a.x));
    if(P.y<2.18)aperture*=smoothstep(-.2,.88,n.y);
    vec3 l=vec3(-2.266,2.55,1.956)-P;
    float fill=.36+.31*max(0.,dot(n,normalize(l)));
    for(int i=-1;i<=1;i+=2){
        vec3 s=vec3(-2.266+.36*float(i),2.377,clamp(P.z,.905,1.893))-P;
        fill+=max(0.,dot(n,normalize(s)))*.089/(.046+dot(s,s));
    }
    if(n.z>.7){
        for(int i=0;i<5;i++){
            vec3 delta=drinks[i]-P;
            float dz=abs(delta.z-.060);
            float dr=max(0.,length(delta.xy)-.03);
            fill*=1.-.86*exp(-65.*dr-124.*dz);
        }
    }
    return vec3(.83,.94,1.)*refrigeratorOpen*aperture*fill;
}
// Surface occlusion from each foot, lid register and the spoon's curved back.
// Centers and tilt follow the bodies. Attenuate as they leave the support.
uniform vec4 pantry[16];
uniform vec4 scoop[3];
float pantryShade(){
    float shade=1.;
    for(int i=0;i<16;i++){
        vec4 p=pantry[i];
        float z=p.z-P.z;
        if(abs(z)>.12||p.w<.001)continue;
        float d=max(0.,length(P.xy-p.xy)-p.w);
        if(d>.13)continue;
        float h=max(0.,z);
        float tight=exp(-d*94.-h*110.);
        float soft=exp(-d*27.-h*30.);
        shade*=1.-.65*tight-.29*soft;
    }
    for(int j=0;j<2;j++){
        vec4 a=scoop[j],b=scoop[j+1];
        vec3 axis=b.xyz-a.xyz;
        float f=clamp(dot(P-a.xyz,axis)/dot(axis,axis),0.,1.);
        vec4 point=mix(a,b,f);
        float gap=max(0.,length(P.xy-point.xy)-point.w);
        shade*=1.-.73*exp(-gap*148.-abs(P.z-point.z)*105.);
    }
    return shade;
}
