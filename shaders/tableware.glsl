// Local firing variation survives a change in the layout or the body pose.
uniform vec4 pottery[14];
uniform vec3 mugSide[2];
uniform mat4 cupFrame[2];

float firedClay(vec3 pos,float pixel,float height,out float iron,out float glaze,out float clay){
    iron=smoothstep(.285,.445,grain3(pos*1310.))*(1.-smoothstep(.0006,.0018,pixel));
    glaze=grain3(pos*62.);
    clay=grain3(pos*24.);
    float wheel=sin(height*159.+glaze*1.7);
    return 1.+.13*glaze+.11*clay-.6*iron+.011*wheel;
}

vec3 insideGlaze(vec3 hit,float radius,float pixel){
    float iron,glaze,clay;
    float tint=firedClay(hit,pixel,hit.z/radius,iron,glaze,clay);
    return vec3(.61,.46,.31)*tint;
}

void stoneware(inout float h,inout float wet){
    float pixel=max(.00007,length(fwidth(rest))*.65);
    vec3 pos=rest;
    if(uv.x<2. && uv.y<6.)pos=(cupFrame[int(uv.y>3.)]*vec4(P,1.)).xyz;
    float iron,glaze,clay;
    float tint=firedClay(pos,pixel,uv.x,iron,glaze,clay);
    float roughness=grain3(pos*273.);
    h=.00019*glaze+.00036*clay+.000022*roughness-.000031*iron;
    rough=159.+42.*glaze;
    if(uv.x<2.){
        float foot=1.-smoothstep(-1.02,-.935,uv.x);
        float lip=smoothstep(.977,1.055,uv.x+.011*glaze);
        float pool=exp(-pow(abs(uv.x-.946+.02*glaze)*21.,2.));
        float wheel=sin(uv.x*159.+glaze*1.7);
        float radius=mod(uv.y,3.);
        float wall=1.-smoothstep(1.,1.06,radius);
        if(uv.y>3.&&uv.y<6.&&radius>.92){
            float dip=smoothstep(-.58,-.53,uv.x+.075*clay+.031*glaze)*(1.-lip);
            base=mix(base,vec3(.121,.322,.289)*(1.+.36*clay+.21*glaze),dip);
        }
        float inside=1.-smoothstep(.912,.922,radius);
        base*=vec3(.81,.89,.90)*(tint-.011*wheel*(1.-wall));
        base*=1.-pool*vec3(.2,.24,.29);
        base=mix(base,vec3(.243,.117,.056),foot*.83+lip*(.62+.26*glaze));
        if(uv.y<6. && marks[0].w>0.){
            int i=int(uv.y>3.);
            vec3 key=vec3(marks[i].xy*137.,float(i)+1.);
            float use=grain(key);
            float line=.66+.18*use;
            float d=uv.x-line+.018*glaze+.008*roughness;
            float stain=(1.-smoothstep(.003,.015+pixel*18.,abs(d)))*min(1.,.001/pixel)
                       +.24*(1.-smoothstep(-.08,0.,d));
            float wear=marks[i].w*(.81+.48*clay+.27*glaze);

            // A sip from either side of the handle. A narrow run dries
            // more heavily at its edges and at the pendant drop.
            vec3 side=mugSide[i], up=pottery[2*i+1].xyz;
            vec3 offset=P-pottery[2*i].xyz;
            vec2 xy=vec2(dot(offset,side),dot(offset,cross(up,side)));
            float turn=atan(xy.y,xy.x+1e-9)/6.2831853;
            vec4 washed=textureLod(cover,vec2(turn,(uv.x+1.045)/2.10),0.);
            vec2 left=1.-(i==0?washed.rg:washed.ba);
            base*=1.-vec3(.30,.62,.84)*inside*stain*wear*left.x;
            float a=(grain(key+4.)-.5)*.85+step(.5,use)*3.14159;
            vec2 dir=vec2(cos(a),sin(a));
            float z=(1.055-uv.x)*.045;
            float x=dot(xy,vec2(-dir.y,dir.x))+.00079*glaze+.00017*roughness;
            float end=.008+.039*grain(key+7.);
            float pin=paperNoise(vec2(z*144.,a*13.));
            x+=.00155*pin+.00035*roughness;
            float w=.00082+.003*exp(-z*230.)+.00074*pin+.00033*roughness;
            float edge=min(max(abs(x)-w,z-end),length(vec2(x,.71*(z-end)))-.00192);
            float aa=.00022+.52*pixel;
            float deposit=smoothstep(end-.005,end+.002,z);
            float track=(1.-smoothstep(-aa,aa,edge))*(.23+.39*deposit)+
                (1.-smoothstep(0.,aa+.00031,abs(edge)))*(.39+.48*roughness+.22*pin)*min(1.,.00065/pixel);
            float sip=1.-smoothstep(.008,.018,length(vec2(x,2.6*z)));
            float tea=(track*(1.-inside)+.43*sip)*wear*step(0.,dot(xy,dir));
            tea*=mix(left.y,left.x,inside);
            base*=1.-vec3(.36,.69,.91)*tea;
            rough=mix(rough,45.,tea);
            h+=.000035*tea;
        }
        rough=mix(rough,12.,foot);
        h+=.000014*wheel*wall*(1.-smoothstep(.0005,.0016,pixel))-.000053*pool;
        return;
    }
    // A small variation in the painted double line and oxide-rich edge.
    float id=floor(uv.x+.5)-3.;
    vec2 q=uv-vec2(id+3.,0.);
    float r=length(q);
    float d=r+.0008*glaze+.00033*roughness+.00044*sin(id*7.);
    float lip=smoothstep(.109,.112,d);
    float stripe=1.-smoothstep(.00073,.00138+pixel*.48,abs(d-.105));
    float hair=(1.-smoothstep(.00014,.00053+pixel*.5,abs(d-.101)))*min(1.,.00069/pixel);
    float pool=exp(-pow(abs(d-.082)*190.,2.));
    float tone=.5+.5*cos(2.*id);
    base=vec3(.638,.656,.549)*(1.+.081*glaze+.104*clay-.46*iron+.053*tone);
    base*=1.-vec3(.17,.105,.075)*pool;
    base=mix(base,vec3(.049,.154,.153),(.77+.24*glaze)*max(stripe,hair));
    base=mix(base,vec3(.21,.124,.066),lip*(.71+.23*clay));
    h+=.000031*sin(d*2150.)-.000116*pool;
    // The UV radius alone cannot distinguish the foot from the face.
    if(id>=5.)return; // dry cupboard stock has no dish water atlas entry
    int k=2*(int(id)+2);
    if(dot(P-pottery[k].xyz,pottery[k+1].xyz)<.0109)return;
    vec2 st=q/.23+.5;
    vec2 film=textureLod(cover,vec2(st.x,(id+st.y)/5.),0.).rg;
    wet=smoothstep(.000008,.000095,film.g);
    if(wet>0.){
        float dJet=length(P.xy-vec2(.23,2.54));
        float flow=int(id)==rinsing?tapState.y*exp(-27.*dJet):0.;
        float rings=sin(493.*dJet-84.*tapState.x+glaze)+.38*sin(800.*dJet-135.*tapState.x);
        h+=film.g+wet*(.000028*roughness+.00043*flow*rings);
        base*=1.-wet*.096;
        rough=mix(rough,322.,wet);
    }
    if(r>.094)return;
    // Short knife trails with light scattering at their edges.
    float scuff=0.;
    for(int i=0;i<9;i++){
        float t=float(i)+id*12.;
        vec2 dir=vec2(cos(t*1.79),sin(t*1.79));
        vec2 p=q+vec2(sin(t*15.),cos(t*41.))*.036;
        float x=dot(p,dir);
        float y=dot(p,vec2(-dir.y,dir.x))+.81*x*x;
        scuff+= (1.-smoothstep(.012,.034,abs(x)))*(1.-smoothstep(0.,.00017+pixel,abs(y)));
    }
    scuff*=min(1.,.00024/pixel);
    h-=.000061*scuff;
    base*=1.-.27*scuff;
    rough=mix(rough,26.,min(1.,scuff));
    // The top dish of the second stack and the one in the sink.
    // A light setting can have a single used dish beside the sink.
    if(id<2.5||marks[3].w==0.||(marks[3].w<.5&&id<3.5))return;
    vec3 key=vec3(marks[3].xy*171.,id);
    float angle=6.283185*grain(key+19.);
    vec2 dir=vec2(cos(angle),sin(angle));
    vec2 p=vec2(dot(q,dir),dot(q,vec2(-dir.y,dir.x)));
    p+=.025*(vec2(grain(key+1.),grain(key+2.))-.5);
    vec2 crumbs=p+.01*key.xy;
    float pulp=.81*paperNoise(crumbs*239.+glaze)+.35*paperNoise(crumbs*471.)+.16*grain3(rest*1310.);
    // A curved sweep pushes sauce out to one side. Tines cut four
    // parallel tracks through it and leave ridges along the cuts.
    float bend=3.+grain(key+3.)*9.;
    float y=p.y+bend*p.x*p.x+.002*glaze;
    float width=.012+.016*grain(key+4.);
    float edge=length(vec2(p.x*.39,y-.028)) - width + .005*clay+.002*pulp;
    float sweep=1.-smoothstep(-.004,.002,edge);
    float ridge=1.-smoothstep(.0003,.002+pixel,abs(edge));
    float fork=y-.02+.17*p.x;
    float tine=abs(mod(fork,.0046)-.0023);
    float cut=(1.-smoothstep(.008,.0092,abs(fork)))*
              smoothstep(-.049,-.018,p.x)*(1.-smoothstep(.016,.039,p.x));
    cut*=min(1.,.0013/pixel);
    float wiped=1.-smoothstep(.00032,.00095+pixel*.5,tine);
    float sauce=sweep*(.37+.42*glaze+.13*pulp)+.33*ridge;
    sauce*=1.+cut*(.35-1.26*wiped);
    float scatter=smoothstep(.264,.409,pulp+.39*glaze)*smoothstep(-.33,.14,paperNoise(crumbs*37.))*
                  (1.-smoothstep(.041,.08,length(p)));
    float amount=marks[3].w<.5?.36:1.;
    float food=clamp(sauce+.83*scatter,0.,1.)*amount*(1.-smoothstep(.077,.092,r));
    food*=pow(max(0.,1.-film.r),.98-.61*scatter+.37*glaze);
    vec3 pigment=mix(vec3(.29,.63,.93),vec3(.54,.88,.99),grain(key+6.));
    base*=1.-pigment*food;
    h+=(.00009+.00029*scatter)*food;
    rough=mix(rough,32.,food*(1.-wet));
}

// Cosine-weighted solid angle of a parallel disk, evaluated off axis.
// A small penumbra keeps the foot stable through sub-mm solver motion.
float diskCover(float r2,float radius,float gap){
    float h=max(gap,.0015);
    float q=r2+h*h-radius*radius;
    return .5*(1.-q*inversesqrt(q*q+4.*h*h*radius*radius));
}

uniform vec4 oakBounds; // x/y min, x/y max
uniform float oakTop;
float supportCover(vec4 bounds,float top){
    vec2 d=max(bounds.xy-P.xy,P.xy-bounds.zw);
    float gap=P.z-top;
    return (1.-smoothstep(-.008,.008,max(d.x,d.y)))*
        smoothstep(-.006,0.,gap)*exp(-max(gap,0.)*39.);
}

float potteryShade(){
    int owner=material!=21 ? -1 : uv.x<2. ? int(uv.y>=3.) : int(floor(uv.x+.5))-1;
    float cover=0.;
    if(owner>=0 && n.z<0.){
        // Return light from the worktop and the four stone slabs around the sink.
        float stone=max(supportCover(vec4(-1.85,2.22,-.09,2.94),.94),
                        supportCover(vec4(.55,2.22,3.15,2.94),.94));
        stone=max(stone,max(supportCover(vec4(-.10,2.22,.56,2.34),.94),
                            supportCover(vec4(-.10,2.72,.56,2.94),.94)));
        cover=smoothstep(0.,.82,-n.z)*max(.87*stone,supportCover(oakBounds,oakTop));
    }
    for(int i=0;i<7;i++){
        if(i==owner)continue;
        vec4 foot=pottery[2*i],axis=pottery[2*i+1];
        vec3 delta=P-foot.xyz;
        float d2=dot(delta,delta);
        if(d2>.0784)continue;
        float gap=-dot(delta,axis.xyz);
        float r2=max(0.,d2-gap*gap);
        float facing=dot(n,axis.xyz);
        float blocked;
        if(facing<0.){
            if(owner<0 || i<2)continue;
            // The well and lip of a lower plate shade the underside above.
            blocked=diskCover(r2,axis.w,-gap-.018)*smoothstep(.010,.016,-gap);
        }else{
            // Nested contours sampled from tableware.dish, each at its own
            // elevation. Take their envelope so a stack blocks light once.
            blocked=diskCover(r2,foot.w,gap)*smoothstep(-.006,0.,gap);
            if(i>=2){
                blocked=max(blocked,diskCover(r2,.078,gap+.0054)*smoothstep(-.011,-.005,gap));
                blocked=max(blocked,diskCover(r2,.091,gap+.0104)*smoothstep(-.016,-.010,gap));
            }
            float lip=gap+(i<2?.014:.0211);
            blocked=max(blocked,diskCover(r2,axis.w,lip)*smoothstep(-.006,0.,lip));
        }
        cover=max(cover,blocked*smoothstep(.06,.84,abs(facing))*(1.-smoothstep(.024,.0784,d2)));
    }
    // Pale glaze and stone return more indirect light into narrow gaps.
    float strength=owner>=0?.73:material==16?.82:.90;
    return 1.-strength*cover;
}

// Rows of the inverse rigid transform; the spare component holds the mug radius.

uniform float teaAge;
uniform vec4 entryAir[2];
uniform vec4 liquidPlane[2]; // cup-local normal and signed level in metres
const float wallSlope=.04/1.83;

// First exit from the truncated cone. Rationalize the positive root on
// outward paths and use the other form for rays crossing the centreline.
float clayPath(vec4 q,vec3 dir){
    float r=.87*q.w+wallSlope*(q.z+.795*q.w);
    float dr=wallSlope*dir.z;
    float b=dot(q.xy,dir.xy)-r*dr;
    float k=dot(dir.xy,dir.xy)-dr*dr;
    float c=min(0.,dot(q.xy,q.xy)-r*r);
    float root=sqrt(max(0.,b*b-k*c));
    float side=b>=0.?-c/max(1e-10,root+b):(root-b)/max(1e-10,k);
    float bottom=max(0.,q.z+.795*q.w)/max(.00001,-dir.z);
    return min(side,min(bottom,1.));
}

vec3 clayNormal(vec3 hit,float radius){
    vec3 side=normalize(vec3(-hit.xy,wallSlope*radius));
    return normalize(mix(vec3(0,0,1),side,smoothstep(.001,.004,hit.z+.795*radius)));
}

vec3 steepedTea(vec3 env, vec3 ray){
    vec4 a=cupFrame[0]*vec4(P,1.);
    int i=length(a.xyz)<.072?0:1;
    vec4 q=cupFrame[i]*vec4(P,1.);
    mat3 frame=mat3(cupFrame[i]);
    vec3 dir=frame*ray;
    float travel=clayPath(q,dir);
    // The dry part of the spoon can cross the reflected ray above the fill.
    float span=min(.165,travel);
    vec3 metal;
    bool steel=spoonHit(P,ray,span,metal);
    vec3 woodNormal,local;
    if(blockHit(P,ray,span,woodNormal,local))
        return wetMaple(local,woodNormal,.00042)*(daylight?vec3(.72,.68,.63):vec3(.29,.18,.1));
    if(steel)
        return roomReflection(reflect(ray,metal),1.8)*vec3(.74,.76,.79);
    vec3 hit=q.xyz+travel*dir;
    float lip=1.035*q.w-hit.z;
    if(lip<-.001)return env;
    vec3 face=transpose(frame)*clayNormal(hit,q.w);
    vec3 ceramic=insideGlaze(hit,q.w,.001);
    vec3 radiance=daylight?vec3(.32,.34,.38)*diffuseGain:vec3(.18,.11,.066);
    radiance*=1.-.65*smoothstep(.001,.047,lip);
    vec3 sun=normalize(vec3(-1.,-.14,.335));
    if(daylight&&beamWeight>0.&&dot(face,sun)>0.)
        radiance+=vec3(2.95,2.02,1.12)*dot(face,sun)*beamWeight*
                  sunAt(P+travel*ray,face,sun);
    return mix(env,ceramic*radiance,smoothstep(-.001,.001,lip));
}

// Follow the ray from the eye through the tea to the glaze, then back
// toward the window through the moving liquid plane. Inverse metres.
vec3 infusion(vec3 light){
    vec4 a=cupFrame[0]*vec4(P,1.);
    int i=length(a.xyz)<.072?0:1;
    vec4 q=cupFrame[i]*vec4(P,1.);
    mat3 frame=mat3(cupFrame[i]);
    vec3 ray=frame*refract(-v,n,1./1.333);
    float path=clayPath(q,ray);
    vec3 steelNormal;
    vec3 worldRay=transpose(frame)*ray;
    bool steel=spoonHit(P,worldRay,path,steelNormal);
    vec3 woodNormal,local;
    bool wood=blockHit(P,worldRay,path,woodNormal,local);
    steel=steel&&!wood;
    vec3 hit=q.xyz+path*ray;
    vec4 plane=liquidPlane[i];
    float depth=max(0.,plane.w-dot(hit,plane.xyz));
    float concentration=clamp(1.+uv.y,0.,1.);
    vec3 extinction=vec3(32.,82.,179.)*concentration;
    vec3 fill=daylight?vec3(.41,.38,.34)*diffuseGain:vec3(.17,.10,.054);
    // The submerged wall sees a smaller opening at depth. Approximate
    // the diffuse return with the projected mouth and a soft clay bounce.
    vec3 face=wood?frame*woodNormal:steel?frame*steelNormal:clayNormal(hit,q.w);
    vec3 aperture=vec3(0.,0.,1.035*q.w)-hit;
    float facing=max(0.,dot(face,normalize(aperture)));
    float sky=.83*q.w*q.w/(.83*q.w*q.w+dot(aperture,aperture));
    float reach=.18+1.53*sky*facing;
    vec3 incoming=fill*reach*exp(-extinction*depth);
    vec3 sun=normalize(vec3(-1.,-.14,.335));
    float cosAir=dot(frame*sun,plane.xyz);
    if(daylight&&beamWeight>0.&&cosAir>0.){
        vec3 toward=-refract(-frame*sun,plane.xyz,1./1.333);
        float travel=depth/max(.001,dot(plane.xyz,toward));
        vec3 entry=hit+toward*travel;
        float opening=.87*q.w+wallSlope*(entry.z+.795*q.w)-length(entry.xy);
        float cosine=max(0.,dot(toward,face));
        if(opening>0. && cosine>0.){
            vec3 world=P+transpose(frame)*(entry-q.xyz);
            float beam=sunAt(world,transpose(frame)*plane.xyz,sun);
            float maxDepth=travel;
            vec3 occluder,point;
            if(!wood&&blockHit(world,-transpose(frame)*toward,maxDepth,occluder,point))beam=0.;
            float flux=cosAir/max(.001,dot(plane.xyz,toward));
            incoming+=vec3(2.95,2.02,1.12)*exp(-extinction*travel)*
                      (beam*beamWeight*flux*cosine*smoothstep(0.,.001,opening));
        }
    }
    float fresnel=.021+.979*pow(1.-clamp(dot(v,n),0.,1.),5.);
    float pixel=.65*length(fwidth(hit));
    vec3 clay=insideGlaze(hit,q.w,pixel);
    // Soft contact along the rounded transition from the wall to the floor.
    float radius=.87*q.w+wallSlope*(hit.z+.795*q.w);
    float corner=length(vec2(radius-length(hit.xy),hit.z+.795*q.w));
    clay*=1.-.38*exp(-corner/.0036);
    vec3 radiance=clay*incoming;
    if(wood){
        float gap=boxGap((P-cubePose[3].xyz)*mat3(cubePose));
        radiance=wetMaple(local,woodNormal,pixel)*incoming;
        radiance*=1.-.23*exp(-max(0.,gap)/.0018);
    }
    if(steel){
        // Trace the polished bowl back to either the clay or the free
        // surface. Internal reflection stays in the drink for one bounce.
        vec3 bounce=reflect(ray,face);
        float side=clayPath(vec4(hit,q.w),bounce);
        float rise=dot(bounce,plane.xyz);
        float toAir=rise>.0001?depth/rise:1.;
        vec3 outside=refract(bounce,-plane.xyz,1.333);
        bool escapes=toAir<side && dot(outside,outside)>.5;
        vec3 start=hit;
        float previous=0.;
        if(toAir<side&&!escapes){
            start+=toAir*bounce;
            previous=toAir;
            bounce=reflect(bounce,plane.xyz);
            side=clayPath(vec4(start,q.w),bounce);
        }
        vec3 reflected;
        if(escapes){
            reflected=roomReflection(transpose(frame)*outside,1.85);
            reflected*=exp(-toAir*extinction);
        }else{
            vec3 wall=start+side*bounce;
            reflected=insideGlaze(wall,q.w,.001)*fill*.72*exp(-(previous+side)*extinction);
        }
        radiance=vec3(.76,.78,.81)*reflected+.14*incoming;
    }
    return light+(1.-fresnel)*exp(-extinction*path)*radiance;
}

// Small rafts of air held at the contact line, fixed to the cup as it moves.
vec3 teaBubbles(vec3 light){
    vec4 a=cupFrame[0]*vec4(P,1.);
    int i=length(a.xyz)<.072?0:1;
    vec4 p=cupFrame[i]*vec4(P,1.);
    float d=p.w*(.87+.04*(p.z/p.w+.795)/1.83)-length(p.xy);
    light=infusion(light);
    if(uv.y<0.&&tapState.w<0.){
        float strike=tapState.y*exp(-length(P.xy-vec2(.23,2.54))*68.);
        float froth=paperNoise(P.xy*1600.+tapState.x*4.1);
        light+=(-uv.y)*strike*(.16+.45*smoothstep(.035,.32,froth))*
               vec3(.88,.94,1.)*(daylight?1.:.46);
    }
    vec2 xy=p.xy*1000.;
    float px=max(.025,length(fwidth(xy))*.55);
    float cluster=paperNoise(xy*.112+float(i)*16.);
    float band=1.-smoothstep(.0005,.0018+.005*max(cluster,0.),d);
    float fill=smoothstep(-.12,.24,cluster)*band*clamp(1.+uv.y,0.,1.);
    // Fresh bubbles collect outside the impact footprint and collapse
    // individually, independent of the serving's older perimeter foam.
    vec4 event=entryAir[i];
    float age=teaAge-event.z;
    float reach=length(p.xy-event.xy);
    float fresh=event.w*smoothstep(.018,.029,reach)*smoothstep(-.25,.25,cluster)
                *smoothstep(0.,.05,age)*(1.-smoothstep(1.,2.8,age));
    vec3 air=vec3(.0);
    for(int j=0;j<2;++j){
        float pitch=j==0?1.82:.79;
        vec2 cell=floor(xy/pitch);
        vec2 center=vec2(grain(vec3(cell,4.)),grain(vec3(cell,7.)));
        vec2 delta=(fract(xy/pitch)-.26-.48*center)*pitch;
        float r=pitch*(.11+.235*grain(vec3(cell,3.)));
        float edge=length(delta)/r;
        float aa=px/r;
        float dome=1.-smoothstep(.82-aa*.55,1.+aa*.55,edge);
        float ring=1.-smoothstep(.04,.21+.53*aa,abs(edge-.78));
        float glint=1.-smoothstep(.04,.34+aa*.45,length(delta/r+vec2(.39,.37)));
        float weight=step(.29,grain(vec3(cell,11.)))*min(1.,1.2/aa);
        float lifetime=12.+144.*grain(vec3(cell,13.));
        float pop=.16+2.45*grain(vec3(cell,17.));
        float old=fill*(1.-smoothstep(lifetime*.81,lifetime,teaAge));
        float trapped=step(.62,grain(vec3(cell,23.)));
        weight*=max(old,.78*fresh*trapped*(1.-smoothstep(pop-.06,pop,age)));
        air+=weight*(dome*vec3(.045,.021,.006)+ring*vec3(.28,.148,.057)
                     +glint*vec3(.87,.79,.63));
    }
    return light+air*(daylight?1.:.33);
}


uniform vec4 shelfFeet[39];
float cupboardContact(){
    float shade=1.;
    for(int i=0;i<39;i++){
        vec4 foot=shelfFeet[i];
        vec3 delta=P-foot.xyz;
        if(abs(delta.z)>.072||foot.w<.001)continue;
        float radius=length(delta.xy);
        // Small contact patch and a broader penumbra below the overhanging lip.
        float gap=abs(delta.z);
        float edge=max(0.,radius-foot.w);
        float tight=exp(-edge*138.-gap*117.);
        float broad=exp(-edge*34.-gap*41.);
        shade*=1.-.54*tight-.34*broad;
    }
    return max(shade,.1);
}
