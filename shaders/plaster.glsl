// Relief and color are locked to the wall, including in mirror passes.
void plaster(vec3 face, inout float height){
    vec2 p=abs(face.x)>.6?P.yz:abs(face.y)>.6?P.xz:P.xy;
    float px=length(fwidth(p));
    float broad=paperNoise(p*3.8)+.46*paperNoise(p*9.7);
    float cloud=paperNoise(p*25.+broad)+.45*paperNoise(p*61.);
    float nib=paperNoise(p*183.)*(1.-smoothstep(.002,.007,px));
    float tooth=paperNoise(p*673.)*(1.-smoothstep(.00045,.0019,px));
    float roller=paperNoise(p*vec2(8.,1.4));
    float dimple=smoothstep(.19,.48,nib+.47*tooth);
    base*=1.+vec3(.077,.087,.093)*broad+.043*cloud+.032*roller+.063*tooth-.049*dimple;
    height=.00061*broad+.00018*cloud+.00016*nib+.000092*tooth-.00012*dimple;
    rough=8.;
}

void millwork(inout float height){
    bool east=P.x>3.31;
    float along=east?P.y:P.x;
    vec2 p=vec2(along,P.z);
    float px=length(fwidth(p));
    float dry=paperNoise(p*61.);
    float flow=paperNoise(p*vec2(11.,388.)+dry*.7)*(1.-smoothstep(.001,.004,px));
    float tooth=paperNoise(p*893.)*(1.-smoothstep(.0003,.0014,px));
    base*=1.+.041*dry+.049*flow+.046*tooth;
    height=.000063*flow+.000035*tooth;
    rough=63.;
    if(!(east||P.y< -2.84))return;
    float dust=.5+.35*paperNoise(p*18.)+.49*dry;
    base*=1.-vec3(.125,.145,.18)*dust*max(n.z,0.);
    if(P.z<.146){
        float phase=marks[0].x*51.;
        float dirt=exp(-P.z*48.)*(1.+.47*paperNoise(p*27.));
        float top=abs(P.z-.125);
        float groove=exp(-top*540.);
        height-=.0012*groove;
        base*=1.-.16*groove-.22*dirt;
        // Broken arcs of rubber transfer from a shoe or vacuum bumper.
        vec2 q=p*vec2(2.6,14.)+vec2(phase,.04);
        vec2 id=floor(q),local=fract(q)-.5;
        float seed=grain(vec3(id,phase));
        local.y+=.24*(seed-.5)+.32*local.x*(grain(vec3(id,4.))-.5);
        local.y+=.38*local.x*local.x;
        float mark=exp(-120.*local.y*local.y-28.*local.x*local.x);
        float trace=smoothstep(-.22,.28,dry+.57*flow+.4*tooth);
        base*=1.-marks[1].w*.57*trace*mark*smoothstep(.39,.91,seed);
    }else if(P.z<.87 && P.z>.23){
        float line=exp(-abs(uv.x-.0056)*1100.);
        base*=1.-.25*line-.14*exp(-abs(uv.x-.019)*1300.);
    }
}

void doorPaint(inout float height){
    vec2 p=rest.yz;
    float px=length(fwidth(p));
    float hand=length((p-vec2(.56,1.073))*vec2(.81,1.));
    float rubbed=exp(-70.*hand*hand);
    float brush=paperNoise(p*vec2(540.,12.))*(1.-smoothstep(.0007,.003,px));
    float body=paperNoise(p*vec2(75.,8.));
    float mottled=paperNoise(p*39.)+paperNoise(p*5.);
    base*=1.+.057*brush+.087*body+.075*mottled;
    base*=1.-rubbed*(.13+.26*mottled);
    height=.00012*brush+.00019*body;
    rough=41.+48.*rubbed;
}

float entryPolish(){
    vec2 q=rest.yz-vec2(.488,.983);
    float grit=paperNoise(rest.yz*140.)+.52*paperNoise(rest.xz*467.);
    float patina=.4+.45*grit+.42*paperNoise(rest.yz*39.);
    float grip=smoothstep(.49,.533,rest.y)*(1.-smoothstep(3.346,3.365,rest.x));
    float slot=min(length(q)-.0039,length(vec2(q.x,q.y-clamp(q.y,-.007,.0)))-.00185);
    float screw=abs(abs(rest.z-1.02)-.072);
    if(rest.x<3.3908 && screw<.004)
        slot=min(slot,max(abs(screw-.45*abs(rest.y-.488))-.00038,abs(rest.y-.488)-.0026));
    float aa=max(.00008,length(fwidth(rest.yz))*.44);
    if(uv.x< -6.5 && rest.x<3.3908 && rest.x>3.385)patina+=3.*(1.-smoothstep(-aa,aa,slot));
    return clamp(1.-.51*patina+.22*grip,0.,1.);
}

// A framed two-ink landscape, the scale of the print in metres.
vec3 landingPrint(vec2 p){
    vec2 q=p/vec2(.239,.326);
    float tooth=paperNoise(p*808.);
    vec3 stock=vec3(.82,.728,.567)*(1.+.11*tooth);
    if(max(abs(q.x),abs(q.y))>1.)return stock;
    vec3 sky=mix(vec3(.73,.56,.391),vec3(.165,.328,.378),smoothstep(-.22,.98,q.y));
    if(length(p-vec2(.085,.124))<.058)sky=vec3(.94,.58,.295);
    for(int i=0;i<5;i++){
        float t=float(i);
        float h=.13-.203*t+.127*sin(q.x*2.9+3.65*t)+.063*paperNoise(p*20.+t)+.021*paperNoise(p*105.+t);
        if(q.y<h)sky=mix(vec3(.269,.36,.322),vec3(.012,.034,.046),t*.25);
    }
    float grainLine=paperNoise(p*vec2(56.,816.));
    return sky*(1.+.35*grainLine+.24*tooth)+stock*.035;
}

void vestibule(inout float h){
    int kind=int(uv.x+.5);
    vec2 p=abs(n.x)>.65?P.yz:abs(n.y)>.65?P.xz:P.xy;
    base=vec3(.865,.791,.627);
    if(kind==0){
        if(P.x>3.55)base=vec3(.42,.489,.432);
        plaster(n,h);
    }else if(kind==1){
        vec2 tile=mat2(.7071,.7071,-.7071,.7071)*(P.xy-vec2(4.1,.89))/.24;
        float seam=min(abs(fract(tile.x)-.5),abs(fract(tile.y)-.5));
        float line=smoothstep(.001,.012+length(fwidth(tile))*.35,seam);
        float pore=paperNoise(p*260.);
        base=mix(vec3(.22,.19,.146),mix(vec3(.053,.076,.066),vec3(.62,.515,.392),
            mod(dot(floor(tile+.5),vec2(1.)),2.)),line);
        base*=1.+.18*pore+.21*paperNoise(p*10.);
        h=.001*line+.00008*pore;
    }else if(kind==2){
        base=vec3(.224,.091,.025)*(1.+.29*paperNoise(p*vec2(27.,429.)));
    }else if(kind==4){
        base=landingPrint(vec2(.89-P.y,P.z-1.39));
    }else if(kind==5){
        base=vec3(.16,.086,.032);
    }
}
