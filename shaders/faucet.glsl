// seconds, impact flux relative to full flow, lever angle, current intercept
uniform vec4 tapState;
uniform int rinsing;
// The spindle coordinates follow the moving lever. Fixed parts use
// world coordinates, with distance along the bend in the second channel.
vec3 mixerFinish=vec3(1.);
void mixer(inout float h,out float polish){
    polish=0.;
    int part=int(round(-uv.x));
    if(part==11){
        base=vec3(.014,.012,.01);
        rough=18.;
        return;
    }
    if(part==12){
        base=rest.y>0.?vec3(.42,.035,.011):vec3(.015,.092,.27);
        rough=80.;
        return;
    }
    if(part==13){
        vec2 st=(P.xy-vec2(.23,2.54))/.00165;
        st.x+=.5*mod(floor(st.y),2.);
        float aa=max(.02,fwidth(P.x)/.00165);
        float hole=1.-smoothstep(.27-aa*.4,.33+aa*.4,length(fract(st)-.5));
        hole=mix(hole,.32,smoothstep(.52,1.2,aa));
        base=vec3(.078,.082,.075)*(1.-.93*hole);
        h=-.00023*hole;
        rough=29.;
        return;
    }
    vec3 local=material==-13?rest:P;
    float px=max(.00002,length(fwidth(local)));
    float line=paperNoise(vec2(uv.y*2850.,local.x*28.+local.y*17.));
    line*=1.-smoothstep(.00014,.00057,px);
    float broad=paperNoise(vec2(uv.y*583.,local.x*15.+local.z*6.));
    float smudge=grain3(local*127.)+.43*grain3(local*350.);
    float rub=part==15?smoothstep(.032,.084,uv.y):0.;
    float wear=smoothstep(.03,.45,smudge)*rub*marks[2].w;
    float scale=0.;
    if(material==5&&marks[2].w>0.){
        float rim=1.-smoothstep(.001,.016,abs(P.z-1.126));
        float foot=1.-smoothstep(.001,.047,abs(P.z-.947));
        float patches=grain3(P*323.)+.4*grain3(P*792.);
        scale=marks[2].w*(rim+.78*foot)*smoothstep(.13,.48,patches+.37*smudge);
    }
    polish=clamp(.52+.38*rub-.41*wear+.27*smudge+.22*line-.53*scale,0.,1.);
    float occlusion=1.-.47*exp(-max(0.,P.z-.94)*227.);
    mixerFinish=(.98+.14*line+.047*broad-.19*wear)*occlusion*mix(vec3(1.),vec3(.78,.85,.97),scale);
    base=vec3(.32,.25,.141)*mixerFinish+vec3(.23,.2,.14)*scale;
    rough=mix(52.,193.,polish);
    h=.0000025*line+.000004*broad+.00004*scale;
}
vec3 mixerReflection(vec3 original,float lod){
    // Circumferential brushing spreads highlights along the spindle.
    vec3 tangent=vec3(0.,0.,1.);
    if(uv.x< -14.5)tangent=normalize(vec3(0.,-sin(tapState.z),cos(tapState.z)));
    else if(uv.x< -13.5){
        float a=clamp((uv.y-.111)/.135,0.,3.141593);
        tangent=vec3(0.,-sin(a),cos(a));
    }else if(P.x>.258&&P.y>2.78&&abs(P.z-1.032)<.022)tangent=vec3(1.,0.,0.);
    vec3 r=reflect(-v,n);
    vec3 spread=(tangent-n*dot(n,tangent))*.119;
    return .54*original+.23*(roomReflection(normalize(r+spread),lod)+roomReflection(normalize(r-spread),lod));
}
// Cubic B-spline reconstruction keeps the reflected normal continuous
// across the 5 mm cells, including at the moving contact line.
vec3 basinSample(vec2 at){
    vec2 size=vec2(textureSize(cover,0));
    vec2 pixel=at*size-.5;
    vec2 t=fract(pixel),s=1.-t;
    vec2 a=s*s*s/6.,b=(4.-6.*t*t+3.*t*t*t)/6.;
    vec2 d=t*t*t/6.,c=1.-a-b-d;
    vec2 lo=(floor(pixel)-.5+b/(a+b))/size;
    vec2 hi=(floor(pixel)+1.5+d/(c+d))/size;
    vec2 w=c+d;
    return mix(mix(texture(cover,lo),texture(cover,vec2(hi.x,lo.y)),w.x),
               mix(texture(cover,vec2(lo.x,hi.y)),texture(cover,hi),w.x),w.y).rgb;
}
vec3 basinTint=vec3(1.);
float drainVisibility=1.;
float strainer(inout float h){
    vec2 q=P.xy-vec2(.23,2.53);
    float radius=length(q);
    float z=P.z-.761;
    float px=max(.00002,length(fwidth(P)));
    int part=int(round(uv.x));
    float brush=paperNoise(vec2(radius*2750.,q.y*76.))*(1.-smoothstep(.00021,.00087,px));
    float pits=paperNoise(q*921.)+.38*paperNoise(q*462.);
    float patina=paperNoise(q*134.)+.5*brush;
    vec3 film=basinSample((P.xy-vec2(-.09,2.34))/vec2(.64,.38));
    float r=length(P.xy-vec2(.23,2.54));
    float impact=tapState.y*step(0.,tapState.w)*(1.-smoothstep(.78,.81,tapState.w));
    float spray=impact*exp(-r*41.);
    float wet=max(smoothstep(.001,.065,film.r),smoothstep(.034,.61,spray));
    float salt=smoothstep(.14,.49,pits+.4*patina)*marks[2].w*(1.-wet);
    float groove=exp(-abs(radius-.044)*2600.);
    basinTint=vec3(1.+.18*brush+.19*patina-.25*groove);
    basinTint*=exp(-vec3(.22,.94,1.92)*film.g-vec3(.14,.42,.66)*(1.-exp(-film.b*11.)));
    if(part==4||part==3){
        // Dark seal at the outer edge and shadowed steel inside the throat.
        drainVisibility=part==4?.034:.19*exp(93.*min(0.,z+.007));
    }else if(part==2){
        drainVisibility=(.37+.63*smoothstep(-.001,.0015,z))*(1.-.52*exp(-abs(radius-.009)*670.));
    }else if(part==1){
        drainVisibility=.22+.78*smoothstep(-.005,.001,z);
    }
    base*=basinTint*drainVisibility;
    base+=vec3(.19,.17,.12)*salt*drainVisibility;
    h=.000004*brush+.000008*pits+.000025*salt;
    h+=spray*.00032*sin(715.*r-86.*tapState.x+1.2*patina);
    rough=mix(138.+31.*patina,210.,wet);
    return wet;
}
float sinkFilm(inout float h){
    vec2 delta=P.xy-vec2(.23,2.54);
    if(abs(delta.x)>.37||abs(delta.y)>.25||P.z>.948||P.z<.752)return 0.;
    float d=length(delta);
    float wash=marks[2].w;

    vec2 p=abs(n.z)>.7?P.xy:vec2(abs(n.x)>abs(n.y)?P.y:P.x,P.z);
    float brush=paperNoise(p*vec2(18.,2130.));
    float grainy=paperNoise(p*vec2(28.,167.));
    float wear=paperNoise(p*16.);
    float px=length(fwidth(p));
    // The map stores total film, dissolved tea and dry residue in mm.
    vec2 basinUV=(P.xy-vec2(-.09,2.34)+.0015*vec2(wear,paperNoise(P.xy*33.)))/vec2(.64,.38);
    vec3 film=basinSample(basinUV)*(1.-smoothstep(.765,.781,P.z));
    float wet=smoothstep(0.,.042,film.r);
    float pigment=1.-exp(-film.b*11.);
    basinTint=exp(-vec3(.22,.94,1.92)*film.g-vec3(.14,.42,.66)*pigment);
    base*=basinTint;
    h+=.000011*brush*(1.-smoothstep(.00013,.00062,px))+.000023*grainy;
    base*=.99+.34*grainy+.17*wear;
    // Calcium rims, with lenses of rinse water collecting on the sides.
    vec2 st=p*76.;
    vec2 cell=floor(st);
    vec2 center=.5+.55*(vec2(grain(vec3(cell,8.)),grain(vec3(cell,9.)))-.5);
    vec2 drop=(fract(st)-center)/76.;
    drop.y*=mix(.63,1.,abs(n.z));
    float r=.00042+.00246*pow(grain(vec3(cell,4.)),2.);
    float q=length(drop);
    float density=(.13*wash+wet*.31)*(.69+.62*wear);
    density*=1.-smoothstep(.06,.26,film.r);
    density*=1.-.83*smoothstep(.87,.95,P.z);
    float visible=smoothstep(1.-density,1.055-density,grain(vec3(cell,5.)))*min(1.,r/max(.0001,px));
    float ring=visible*(1.-smoothstep(.00008,.00028+px,abs(q-r)));
    float bead=visible*(1.-smoothstep(.75*r,r+px*.45,q))*max(wet,.39*wash);
    h+=.43*bead*r*max(0.,1.-q*q/(r*r))+.000041*ring;
    base+=vec3(.28,.24,.19)*ring;
    float damp=wet*(.54+.46*smoothstep(.044,.33,film.r));
    h+=.00078*min(4.,film.r)+.00006*damp;
    rough=mix(rough,42.,pigment);
    // Short capillary waves radiate from the stream's impact.
    float impact=tapState.y*step(0.,tapState.w)*(1.-smoothstep(.78,.81,tapState.w));
    float wave=sin(477.*d-tapState.x*89.+.61*grainy)+.46*sin(739.*d-tapState.x*118.);
    h+=.00039*impact*exp(-d*25.)*wave;
    if(P.z<.786){
        for(int i=2;i<10;i++){
            vec4 hit=impacts[i];
            if(abs(hit.z-.761)>.001||hit.w<.005)continue;
            float r=length(P.xy-hit.xy);
            float pulse=hit.w*exp(-r*37.);
            h+=.00031*pulse*sin(474.*r-75.*liquidTime+.57*grainy);
            damp=max(damp,pulse);
        }
    }
    rough=mix(rough,194.,max(bead,damp));
    return max(bead,damp);
}
vec3 tapLight(float radius,vec3 original){
    float fresnel=.021+.979*pow(1.-clamp(dot(v,n),0.,1.),5.);
    vec3 env=roomReflection(reflect(-v,n),.8);
    vec2 dims=vec2(textureSize(albedo,0));
    vec3 refracted=refract(-v,n,.7502);
    vec2 shift=(vp*vec4(refracted+v,0.)).xy*min(.048,.008*radius);
    if(uv.y< -2.5){
        float d=length(P.xy-vec2(.23,2.54));
        float spray=rinsing>=0 && int(uv.x+.5)==rinsing+1?tapState.y*exp(-d*54.):0.;
        // The second mesh coordinate carries local water depth in mm.
        // Project the transmitted ray onto the visible dish beneath it.
        float depth=max(0.,-3.-uv.y)*.001;
        vec3 target=P+refracted*depth/max(.4,-dot(n,refracted));
        vec4 clip=vp*vec4(target,1.);
        vec2 st=.5+.5*clip.xy/max(.001,clip.w);
        env+=stripReflection(reflect(-v,n),.018);
        vec3 transmitted=dims.x>1.?textureLod(albedo,st,0.).rgb:original;
        float bubbles=smoothstep(.08,.4,paperNoise(P.xy*1240.+tapState.x*2.8));
        vec3 absorption=exp(-depth*vec3(5.,1.6,.8));
        return mix(transmitted*absorption,env,fresnel+.012)+spray*(.11+.52*bubbles);
    }
    if(radius==0.){
        // Ripples on a transparent fill, bounded by the cup wall.
        float d=length(P.xy-vec2(.23,2.54));
        float splash=tapState.y*step(tapState.w,0.)*exp(-d*59.);
        shift+=.028*(refracted+v).xy;
        shift+=splash*.013*normalize(P.xy-vec2(.23,2.54)+.00001)*sin(d*650.-tapState.x*86.);
        fresnel+=.08*splash;
    }
    vec3 behind=dims.x>1.?textureLod(albedo,gl_FragCoord.xy/dims+shift,0.).rgb:env;
    float bubbles=paperNoise(vec2(P.z*266.+tapState.x*361.,P.x*1408.));
    float foam=(.056+.105*bubbles)*smoothstep(1.,4.,radius);
    if(uv.y< -2.36){
        vec2 radial=P.xy-vec2(.23,2.54);
        float r=length(radial);
        float impact=tapState.y*exp(-r*123.);
        vec3 ray=reflect(-v,n);
        vec3 highlight=env+stripReflection(ray,.018);
        // Advect clusters of air outwards from the strike point.
        vec2 stream=radial/max(r,.0001);
        vec3 p=vec3(stream*9.,r*890.-tapState.x*59.);
        float air=grain3(p)+.46*grain3(p*2.63);
        float froth=impact*(.13+.69*smoothstep(.08,.39,air));
        vec4 exitPoint=vp*vec4(P+refracted*(radius*.001/max(.4,-refracted.z)),1.);
        vec2 sampleUV=.5+.5*exitPoint.xy/max(.001,exitPoint.w);
        vec3 water=dims.x>1.?textureLod(albedo,sampleUV,0.).rgb:env;
        return mix(water*vec3(.965,.99,1.),highlight,fresnel)+froth*(daylight?.82:.48);
    }
    if(uv.y< -2.1){
        // The clear falling sheet picks up highlights from the finite
        // kitchen lights. Air entrainment is concentrated at breakup.
        vec3 ray=reflect(-v,n);
        vec3 reflected=env+stripReflection(ray,.022);
        float scatter=(.012+.022*bubbles)*smoothstep(.4,1.8,radius);
        return mix(behind*vec3(.97,.995,1.),reflected,fresnel)+vec3(scatter);
    }
    if(radius==0.){
        float d=length(P.xy-vec2(.23,2.54));
        float strike=tapState.y*step(tapState.w,0.)*exp(-d*68.);
        float air=paperNoise(P.xy*1600.+tapState.x*4.1);
        foam+=strike*(.16+.45*smoothstep(.035,.32,air));
        foam+=.073*smoothstep(.848,.9,uv.x);
        fresnel+=.07;
    }
    return mix(behind*vec3(.947,.988,1.),env,fresnel)+original*.22+foam*vec3(.88,.94,1.)*(daylight?1.:.46);
}
