// Previous cup positions, footprint radius and residue strength. Distances in m.
uniform vec4 marks[4];
uniform bool wipeMap;
void residue(int start, inout float h){
    float px=max(.0001,length(fwidth(P.xy))*.6);
    for(int i=start;i<start+2;i++){
        vec4 m=marks[i];
        vec2 q=P.xy-m.xy;
        if(m.z<=0. || m.w<=0. || dot(q,q)>.015)continue;
        float d=length(q)-m.z;
        float fine=paperNoise(P.xy*470.);
        float flow=paperNoise(P.xy*48.);
        // Dried residue follows a partially wetted foot. A second,
        // fainter arc records the small shift before the cup came to rest.
        vec2 dir=q/max(.0001,length(q));
        float angle=6.283*grain(vec3(m.xy,11.));
        vec2 drift=vec2(cos(angle),sin(angle));
        float pooling=smoothstep(-.58,.59,dot(dir,drift)+.64*flow);
        float pores=paperNoise(P.xy*(start==0?vec2(760.,134.):vec2(431.)));
        float edge=d+.0016*flow+.00085*fine+.00077*pores;
        float width=max(.00034,.00071+.00125*pooling+.0012*flow+.0011*fine);
        float broken=smoothstep(-.23,.23,flow+.52*paperNoise(P.xy*126.)+.41*fine+.29*(pooling-.5));
        float halo=1.-smoothstep(.0,width+px,abs(edge));
        float rim=halo*min(1.,width/px)*broken;
        float shifted=length(q+.0043*drift)-m.z+.00069*fine;
        float trace=(1.-smoothstep(.00013,.00098+px,abs(shifted)))*min(1.,.001/px);
        rim+=.49*trace*pooling*smoothstep(-.27,.21,pores+flow);
        float bloom=(1.-smoothstep(.001,.006+px,abs(edge)))*(.5+flow)*(.35+pooling);
        float core=(1.-smoothstep(-.005,.002+px,edge))*(.55+fine);
        // Isolated drying droplets along the path of the lifted cup.
        // Rotate the scatter with the cup's displacement. Hash the previous
        // position so different marks never share a translated spot pattern.
        vec2 track=vec2(dot(q,drift),dot(q,vec2(-drift.y,drift.x)));
        // A wet crescent pulled out from under the foot and partly wiped.
        // Measure in metres along and across the old slide direction.
        float phase=grain(vec3(m.xy,19.));
        float reach=.016+.020*phase;
        vec2 film=track-vec2(m.z+.31*reach,0.);
        film.y+=.21*film.x+5.*film.x*film.x;
        float front=length(film*vec2(1.,1.43-.46*phase))-reach;
        front+=.009*flow+.003*paperNoise(P.xy*141.)+.00074*pores;
        float area=1.-smoothstep(-.001,.001+px,front);
        float tide=(1.-smoothstep(.0001,.0011+px,abs(front)))*min(1.,.0011/px);
        float inner=1.-smoothstep(.0001,.00074+px,abs(front+.0036+.002*flow));
        vec2 swipe=film;
        swipe.y+=.004*sin(44.*film.x+angle);
        float fibers=paperNoise(swipe*vec2(42.,748.));
        float streak=smoothstep(.01,.39,fibers+.4*flow)*(1.-smoothstep(.0006,.002,px));
        float fan=(1.-smoothstep(.007,.024,abs(swipe.y)))*smoothstep(-.01,.01,film.x)*
                  (1.-smoothstep(.029,.057,film.x));
        float faded=smoothstep(-.38,.17,pores*.33+flow+.24*fine);
        float smear=(.52+.48*phase)*(1.-smoothstep(.096,.116,length(q)))*
                    ((.47*tide+.18*inner*min(1.,.00074/px)+.105*area)*faded+
                     .23*fan*streak);
        vec2 cell=floor(track/.013);
        vec2 uv=fract(track/.013)-.5;
        vec2 seed=cell+floor(m.xy*1031.);
        vec3 r=vec3(grain(vec3(seed,1.)),grain(vec3(seed,7.)),grain(vec3(seed,12.)));
        vec2 local=(uv-(r.xy-.5)*.46)*.013;
        vec2 center=(cell+.5+(r.xy-.5)*.46)*.013;
        float trail=smoothstep(-.025,.018,center.x)*(1.-smoothstep(.008,.042,abs(center.y)));
        float radius=.00052+.00165*r.x*r.x+.00036*trail;
        float dist=length(local*vec2(.95,1.+.29*r.y))+.00041*fine;
        float ringlet=1.-smoothstep(0.,.00039+px,abs(dist-radius));
        float bead=1.-smoothstep(radius*.38,radius+px,dist);
        float drop=step(.95-.26*trail,r.z)*(1.-smoothstep(.068,.111,length(q)))*
                   ((.53+.39*r.y)*ringlet+.36*bead)*min(1.,radius/px);
        vec2 tile=clamp(q/.24+.5,vec2(.008),vec2(.992));
        vec2 mask=wipeMap?textureLod(cover,vec2(tile.x,(48.+64.*(float(i)+tile.y))/float(textureSize(cover,0).y)),0.).rg:vec2(1.,0.);
        float left=mask.r;
        float wet=clamp(left*m.w*(.76*rim+.24*bloom+.09*core+.63*drop+smear),0.,1.);
        float drag=clamp(mask.g*(.73+.52*pores+.34*fine),0.,1.);
        wet+=drag*(1.-wet);
        // A damp cloth caught part of the old deposit. Bundles of fibres
        // follow a shallow arc along the stroke, with a broken drying edge.
        float sweepRadius=.19+.24*phase;
        float across=length(track-vec2(.014,sweepRadius+m.z*.76))-sweepRadius;
        float sweepWidth=.011+.009*grain(vec3(m.xy,31.));
        float band=across+.0011*flow+.00042*fine;
        float arcMask=1.-smoothstep(.072,.114,length(q));
        float taper=smoothstep(-.086,-.022,track.x+.024*flow)*
                    (1.-smoothstep(.034,.099,track.x+.016*flow));
        float trackMask=left*m.w*arcMask*taper;
        float stripe=paperNoise(vec2(track.x*12.,band*354.));
        float filament=paperNoise(vec2(track.x*18.,band*913.));
        float lines=stripe*(1.-smoothstep(.001,.0035,px))+
                    .63*filament*(1.-smoothstep(.00042,.0014,px));
        float residueBand=1.-smoothstep(.28*sweepWidth,sweepWidth+px,abs(band));
        float border=1.-smoothstep(.0001,.00088+px,abs(abs(band)-sweepWidth));
        float veil=trackMask*clamp(residueBand*(.12+.46*lines+.12*flow)+
                   border*min(1.,.001/px)*(.24+.35*flow),0.,1.);
        rough=mix(rough,29.,veil);
        wet+=veil*(1.-wet);
        h+=.000012*veil;
        // Oil transferred by fingertips as the cup was set down. Keep it
        // within the same 24 cm wipe field as the dried liquid.
        vec2 pad=track-vec2(-m.z-.023,.009);
        if(abs(pad.x)<.034 && abs(pad.y)<.043){
            float index=clamp(floor(pad.y/.018+.5),-1.,1.);
            float seedPad=grain(vec3(m.xy,index+32.));
            pad.y-=.018*index;
            pad.x+=.006*index*index+.007*(seedPad-.5);
            pad.y+=.14*pad.x+.00048*fine;
            float contact=1.-smoothstep(.004,.0086,length(pad*vec2(.62,1.)));
            float slide=1.-smoothstep(.003,.008,length((pad+vec2(.007,0.))*vec2(.43,1.)));
            float ridges=length((pad+vec2(.004,-.001))*vec2(.79,1.));
            float whorl=cos(6.283*(ridges/.00049+.28*pores))*(1.-smoothstep(.00008,.00023,px));
            float oil=left*m.w*clamp((contact*(.64+.28*whorl)+.33*slide)*
                      (.82+.61*fine+.42*flow+.54*pores),0.,1.);
            rough=mix(rough,168.,oil);
            base*=1.-vec3(.17,.20,.24)*oil;
        }
        // Old rings range from chalky mineral deposits to amber tea.
        // Stain follows the open grain beyond the concentrated drying edge.
        float tea=smoothstep(.35,.69,fract(m.x*31.7+m.y*5.9));
        float wick=paperNoise(P.xy*(start==0?vec2(817.,79.):vec2(279.)));
        float spread=1.-smoothstep(.00025,.0026+px,abs(edge)+.002*wick);
        float tint=left*m.w*(.31*spread*broken+.17*core*pooling);
        vec3 scale=start==0?vec3(.54,.41,.29):vec3(.84,.82,.77);
        vec3 chalk=mix(base,scale,wet*(.52+.24*pores));
        vec3 amber=base*exp(-vec3(.94,1.91,2.63)*(.78*wet+.56*tint));
        base=mix(chalk,amber,tea);
        rough=mix(rough,mix(52.,128.,tea),wet);
        h+=left*m.w*(.000032*drop+.000021*rim+.000014*smear)+.000012*drag;
    }
}

// Each group stores a short contact path, support height, foot radius,
// and mean depths. The texture holds tilt-weighted sector depths.
uniform vec4 footprints[96];
uniform int printCount;
float rinsedFoot(inout float h){
    if(printCount==0)return 0.;
    float px=max(.0001,length(fwidth(P.xy))*.56);
    float water=0.,peak=0.,tide=0.;
    for(int j=0;j<printCount;j++){
        vec4 p=footprints[2*j];
        vec4 info=footprints[2*j+1];
        if(abs(P.z-info.x)>.001)continue;
        vec2 a=P.xy-p.xy,b=P.xy-p.zw;
        if(dot(a,a)>.004)continue;
        vec2 path=p.zw-p.xy;
        vec2 q=a-path*clamp(dot(a,path)/max(1e-10,dot(path,path)),0.,1.);
        float d=max(length(q)-info.y,info.y-max(length(a),length(b)));
        if(d>.004+px)continue;
        // Wrap horizontally across the sector seam. Each row belongs
        // to one original footprint and stays fixed in world coordinates.
        vec2 radial=(a+b)*.5;
        float arc=atan(radial.y,radial.x)*.159154943+.5/64.;
        info.zw=textureLod(cover,vec2(arc,(float(j)+.5)/float(textureSize(cover,0).y)),0.).rg;
        // Break the contact line into wet lobes. Mineral deposits
        // retain the original extent after the thinner arcs evaporate.
        float load=1.-exp(-info.w*29000.);
        float weave=paperNoise(P.xy*vec2(740.,274.));
        float flow=paperNoise(P.xy*63.)+.46*paperNoise(P.xy*165.);
        float grainBand=paperNoise(P.xy*vec2(392.,66.));
        float filmDepthVariation=flow+.7*grainBand+.47*weave;
        float width=max(.00020,.00056+.00108*load+.00195*filmDepthVariation);
        float edge=d+.00066*weave+.00113*flow-width;
        // A broader capillary halo on the porous grain outside the foot.
        float wick=P.z<.8 ? smoothstep(.07,.44,grainBand+.53*weave) : 0.;
        edge-=wick*.0014*load;
        float film=(1.-smoothstep(-px-.0004,px+.0002,edge))*min(1.,width/px);
        float contact=smoothstep(-.37,.21,filmDepthVariation+.095);
        // Irregular beads adjacent to the rim where the film breaks up.
        float beads=smoothstep(.21,.40,paperNoise(P.xy*565.)+.19*flow);
        film=max(film,beads*(1.-smoothstep(.001,.0038,d))*min(1.,.00086/px));
        float saturation=clamp(info.z/max(info.w,1e-9),0.,1.);
        float connected=smoothstep(-.26,.25,filmDepthVariation-.38+.92*saturation);
        water+=info.z*film*contact*connected;
        peak+=info.w*film*contact;
        float ridge=1.-smoothstep(.00006,.00051+px,abs(edge));
        float haze=1.-smoothstep(0.,.00185+px,abs(edge));
        tide+=info.w*contact*(ridge*min(1.,.00072/px)+.19*haze*min(1.,.00185/px));
    }
    float wet=1.-exp(-water*48000.);
    float chalk=(1.-wet)*(.34*(1.-exp(-peak*36000.))+.66*(1.-exp(-tide*46000.)));
    bool wood=P.z<.8;
    if(material==25)base+=vec3(.128,.104,.074)*chalk;
    else if(wood)base=mix(base,vec3(.57,.43,.30),chalk*.45);
    else base*=1.-vec3(.16,.19,.22)*chalk;
    base*=mix(vec3(1.),wood?vec3(.46,.43,.38):vec3(.68,.73,.75),wet);
    h+=.000021*chalk+min(.0001,water)*1.65;
    rough=mix(rough,177.,wet);
    return wet;
}

float pressedFold(vec2 uv,float phase){
    // Washed-in folds with a ridge and a wider shadow on either side.
    float s=uv.x-.5+.013*sin(uv.y*9.+phase)+.004*paperNoise(uv*22.);
    float width=.014+.006*sin(uv.y*11.+phase);
    float t=s/width;
    return (.74+.26*sin(uv.y*15.))*(exp(-t*t)-.34*exp(-.17*t*t));
}

uniform vec4 pools[64],impacts[10],streaks[32];
uniform int streakCount;
uniform float edgeWet[32];
uniform vec4 traces[48];
uniform int traceCount;
float edgeFilm(inout float height){
    if(streakCount==0||P.z<.677||P.z>.941)return 0.;
    float wet=0.,stain=0.;
    float noise=paperNoise(P.xy*195.+P.z*42.);
    for(int i=0;i<streakCount;i++){
        vec4 mark=streaks[i];
        float drop=mark.z-P.z;
        if(drop<0.||drop>.06)continue;
        float d=length(P.xy-mark.xy);
        float width=mark.w*(.18+.93*exp(-drop*132.))*(1.+.43*noise);
        float end=mark.w*(2.4+noise);
        float film=(1.-smoothstep(.55*width,width+.0007,d))*(1.-smoothstep(.7*end,end,drop));
        wet=max(wet,film*edgeWet[i]);
        stain=max(stain,film*(1.-edgeWet[i]));
    }
    base*=1.-vec3(.12,.21,.29)*stain*(1.-wet);
    base*=mix(vec3(1.),vec3(.50,.26,.15),wet);
    height+=wet*.00018;
    rough=mix(rough,166.,wet);
    return wet;
}
uniform float liquidTime;
uniform int poolCount,teaCount;
uniform float filmDepth[64];
// Blend wet footprints in world space. The border pins on irregularities
// in the supporting surface, while the thin middle keeps its grain visible.
float spilledTea(inout float height){
    if(poolCount==0&&traceCount==0)return 0.;
    float field=0.,thickness=0.,tannin=0.;
    vec2 gradient=vec2(0.);
    float px=max(.0002,length(fwidth(P.xy)));
    for(int j=0;j<poolCount;j++){
        vec4 pool=pools[j];
        if(abs(P.z-pool.z)>.002)continue;
        vec2 delta=P.xy-pool.xy;
        float r=max(pool.w,.001);
        float q=dot(delta,delta)/(r*r);
        if(q<1./.55){
            float contribution=1.-q*.55;
            field+=contribution;
            thickness+=contribution*filmDepth[j];
            if(j<teaCount)tannin+=contribution*filmDepth[j];
            gradient-=1.1*delta/(r*r);
        }
    }
    float old=0.,scale=.001;
    for(int j=0;j<traceCount;j++){
        vec4 t=traces[j];
        if(abs(P.z-t.z)>.002)continue;
        vec2 delta=P.xy-t.xy;
        float q=dot(delta,delta)/(t.w*t.w);
        if(q<2.){
            old+=max(0.,1.-q*.55);
            scale=max(scale,t.w);
        }
    }
    if(max(field,old)==0.)return 0.;
    float variation=.18*paperNoise(P.xy*54.)+.07*paperNoise(P.xy*210.);
    float edge=field+variation;
    float invGradient=1./max(8.,length(gradient));
    float distanceIn=(edge-.44)*invGradient;
    float wet=field>0.?smoothstep(-px*.50,px*.50+.00035,distanceIn):0.;
    if(old>0.){
        // Solids collect along the original contact line. Fine grain breaks
        // up the rim while a faint wash remains on exposed interior patches.
        float tide=old+variation-.44;
        float fine=paperNoise(P.xy*548.);
        float pigment=clamp(.71+.62*paperNoise(P.xy*94.)+.44*fine,.06,1.);
        float width=.0016+.00092*fine;
        float line=1.-smoothstep(.0,width+px,abs(tide)*scale);
        float core=smoothstep(-.03,.09,tide);
        float tea=(1.-wet)*pigment*(.63*line*min(1.,width/px)+.18*core);
        base*=1.-vec3(.34,.64,.84)*tea;
        height+=.000038*tea;
        rough=mix(rough,48.,tea);
    }
    if(field==0.)return 0.;
    // The curved contact line catches grazing light. Its width and optical
    // path fall as the liquid thins. Smooth out the substrate's microrelief.
    float depth=clamp(thickness/field,.04,1.25);
    float width=.00065+.0021*depth;
    float profile=1.-exp(-max(0.,distanceIn+.00015)/width);
    height=mix(height,.00155*depth*profile,wet);
    vec2 outward=-gradient*invGradient;
    n=normalize(mix(n,normalize(vec3(.79*outward*(1.-profile)*sqrt(depth),1.)),wet));
    for(int i=0;i<10;i++){
        float r=length(P-impacts[i].xyz);
        float strength=wet*impacts[i].w*exp(-r*34.);
        height+=.00047*strength*sin(r*455.-liquidTime*35.+1.6*paperNoise(P.xy*115.));
    }
    // Shorter paths near the rim transmit more of the support colour.
    vec3 transmittance=exp(-vec3(.67,1.39,2.04)*depth*(.38+.62*profile));
    float strength=clamp(tannin/max(.00001,thickness),0.,1.);
    vec3 clearWater=P.z<.8?vec3(.68,.66,.62):vec3(.89,.91,.93);
    base*=mix(vec3(1.),mix(clearWater,transmittance,strength),wet);
    rough=mix(rough,210.,wet);
    return wet*(1.-smoothstep(.028,.08,px));
}

// Local branch sections through the sawn face. Bend the veneer scan and
// its tangent frame together. The world-space dirt layer stays independent.
vec2 figuredWalnut(out vec3 branch){
    branch=vec3(0.);
    if(P.z<.7399||P.z>.7401||abs(P.y)>.78||abs(P.x-.91)>.37)return uv;
    vec4 knot=vec4(.872,-.449,.011,.019);
    if(P.x<.692)knot=vec4(.615,-.309,.0055,.012);
    else if(P.x<.824)knot=vec4(.778,.508,.008,.023);
    else if(P.x>.984)knot=vec4(1.211,.149,.014,.024);
    vec2 q=(P.xy-knot.xy)/knot.zw;
    float curl=paperNoise(P.xy*vec2(35.,11.));
    q.x+=.12*q.y+.24*curl;
    q.y+=.11*paperNoise(P.xy*62.);
    q.x+=.09*sin(1.8*q.y)*exp(-abs(q.x));
    float r=length(q);
    float ripple=paperNoise(P.xy*183.);
    branch=vec3(q,max(.001,r+.083*ripple));
    float bend=tanh(.72*q.x)*exp(-.065*q.x*q.x-.113*q.y*q.y);
    float drift=.0029*paperNoise(P.xy*vec2(16.,4.));
    return uv-vec2(0.,.73*(drift+knot.z*1.03*bend));
}

void branchWood(vec3 branch,vec2 scan,inout float h){
    float r=branch.z;
    float px=max(.00003,fwidth(P.x));
    vec4 d=abs(P.x-vec4(.692,.824,.984,1.119));
    float seam=min(min(d.x,d.y),min(d.z,d.w));
    base*=1.-.32*min(1.,.00031/px)*(1.-smoothstep(.0,.00021+1.3*px,seam));
    // Adjacent planks have unrelated branch origins. Bound the filter
    // radius to avoid bleeding heartwood across a glue line.
    float aa=clamp(fwidth(r),.003,.56);
    float heart=1.-smoothstep(.69-aa,1.03+aa,r);
    float bark=1.-smoothstep(.022,.134+aa,abs(r-.93));
    float stain=paperNoise(P.xy*92.);
    float phase=length(branch.xy-vec2(.14,-.23))*4.27+.2*sin(r*8.)
               +.35*paperNoise(P.xy*260.)+.55*stain;
    float ring=cos(6.283*phase)*(1.-smoothstep(.2,.64,fwidth(phase)));
    ring*=.45+.8*stain;
    float fibre=paperNoise(P.xy*vec2(1190.,360.))*(1.-smoothstep(.00021,.001,px));
    float dusk=exp(-r*r*.39);
    // A narrow irregular split along the branch, closing toward its ends.
    float crack=abs(branch.x+.071*paperNoise(P.xy*371.)-.29*branch.y);
    float split=(1.-smoothstep(.008,.03+aa,crack))*min(1.,.044/aa)*
                (1.-smoothstep(.09,.84,abs(branch.y+.12)));
    base*=1.-vec3(.13,.25,.33)*dusk;
    base*=1.-.34*heart-.42*bark+.24*heart*stain+.13*ring*dusk-.39*split+.27*heart*fibre;
    h+=.000014*ring*dusk-.000073*bark-.000108*split+.000029*fibre*heart;
    rough=mix(rough,25.,heart);
    // Open vessels below scan resolution. Use the same warped coordinates
    // as the veneer so the fibres part around the knot. Resolve the two
    // scales separately as the pixel footprint grows.
    vec2 wood=scan/vec2(.56,.73);
    float footprint=max(length(dFdx(wood)),length(dFdy(wood)));
    float visible=1.-smoothstep(.00012,.00054,footprint);
    if(visible>0.){
        wood.y+=.00021*paperNoise(wood*vec2(112.,390.));
        float pores=paperNoise(wood*vec2(803.,4850.));
        float fibreBand=paperNoise(wood*vec2(124.,1480.));
        float pits=smoothstep(.245,.48,pores+.28*fibreBand);
        float fine=1.-smoothstep(.000053,.00023,footprint);
        float depth=visible*mix(1.,.22,heart);
        base*=1.+depth*(.153*fibreBand+fine*(.082*pores-.265*pits));
        h+=depth*(.000009*fibreBand-.000011*fine*pits);
        rough=mix(rough,18.,.57*depth*fine*pits);
    }
}

// Five edge-glued walnut boards. The exposed cross sections show the
// intersection of the saw plane with the annual rings and open vessels.
void walnut(inout float h, vec3 face){
    float board=dot(step(vec4(.692,.824,.984,1.119),vec4(P.x)),vec4(1));
    float id=grain(vec3(board,12.,3.));
    base*=vec3(1.05,.95,.85)+vec3(.22,.19,.13)*(id-.5);
    float px=max(.00003,length(fwidth(P)));
    float cut=smoothstep(.32,.93,abs(face.y));
    if(abs(P.y)>.774){
        vec2 p=vec2(P.x,P.z)*1000.;
        vec2 q=vec2(mod(p.x,10000.)-610.-board*145.+(id-.5)*156.,p.y-710.+54.+id*91.);
        q.y+=.9*paperNoise(p*.033)+.19*paperNoise(p*.135);
        float r=length(q);
        float year=.34*r+.54*sin(.28*r)+.61*sin(.115*r)+.16*paperNoise(p*.068);
        float growth=cos(6.283*year);
        float grainBand=(.089*growth-.18*pow(.5-.5*growth,5.))*(1.-smoothstep(.26,.59,fwidth(year)));
        float pore=paperNoise(p*2.6);
        float pin=smoothstep(.19,.42,pore)*(1.-smoothstep(.00014,.00068,px));
        float stain=paperNoise(p*.054);
        vec3 end=vec3(.125,.083,.057)*(1.+.33*(id-.5)+grainBand+.26*stain-.39*pin+.15*pore);
        base=mix(base,end,cut);
        n=normalize(mix(n,face,cut));
        rough=mix(rough,36.,cut);
        h+=cut*(.000091*grainBand-.000023*pin);
    }
    if(face.z<.9 || P.z<.739)return;
    // Burnishing at the near working edge, with fine crossing scuffs in the finish.
    float hand=exp(-max(P.x-.54,0.)*24.)*exp(-pow(abs(P.y+.25)*1.9,2.));
    float wipe=paperNoise(P.xy*vec2(92.,8.));
    rough+=hand*(44.+22.*wipe);
    base*=1.+hand*(.083+.09*wipe);
    if(px>.004)return;
    float score=0.;
    for(int j=0;j<2;j++){
        vec2 uv=mat2(.829,.559,-.559,.829)*P.xy;
        if(j==1)uv=mat2(.23,-.973,.973,.23)*P.xy;
        vec2 cell=floor(uv/.105);
        vec2 local=fract(uv/.105)-.5;
        float a=grain(vec3(cell,3.));
        float b=grain(vec3(cell,8.));
        float y=local.y+.65*(a-.5)+local.x*(b-.5)*.47+.042*local.x*local.x;
        float w=.00012+.00024*b;
        score+=smoothstep(.52,.86,b)*(1.-smoothstep(.08,.21+a*.26,abs(local.x)))*
            (1.-smoothstep(0.,w+px,abs(y)*.105))*min(1.,w/px);
    }
    base+=vec3(.11,.082,.05)*score;
    h-=.000074*score;
    rough=mix(rough,19.,score);
}

// The parquet occupies the full 7 x 6 m ground plane. The floor draw
// borrows the weave sampler and reads radiance plus height above the finish.
uniform bool floorMirror;
void floorFinish(float scanned,out float polish){
    vec2 p=P.xy;
    float grain=paperNoise(p*vec2(7.,12.));
    float cloud=paperNoise(p*2.2)+.55*grain;
    // Satin patches along the aisle, in front of the sink and near the door.
    float path=abs(p.x-.11-.18*sin(p.y*2.3));
    float prep=length(vec2(max(0.,abs(p.x-.72)-1.67),p.y-1.67));
    float entry=abs(p.x-2.13+.32*p.y);
    float worn=1.-smoothstep(.06,.63,min(min(path,prep),entry)+.21*cloud);
    polish=clamp(.63-.81*scanned+.36*worn+.27*cloud,.03,.94);
    base*=vec3(.91,.94,.99)*(1.+.135*cloud+.078*worn);
    rough=mix(24.,121.,polish);
}

vec3 floorLight(vec3 light,float polish){
    vec2 size=vec2(7.,6.);
    vec2 st=P.xy/size+.5;
    float height=textureLod(cloth,st,0.).a;
    if(height<=0.)height=2.;
    // A cone of reflected directions intersects the plane closer to the
    // shading point for nearby objects. Preserve contact at the caster.
    float cosine=max(.065,v.z);
    float lever=eye.z*height/(eye.z+height);
    float blur=mix(.167,.051,polish)*lever;
    vec2 warp=n.xy*lever*.36;
    vec2 axis=normalize(v.xy+vec2(.00001,0.));
    float spread=blur*min(3.2,1./cosine-1.)*.65;
    vec2 delta=axis*spread/size;
    vec2 q=st+warp/size;
    float lod=clamp(log2(max(1.,blur*129.)),0.,6.);
    vec3 reflected=.40*textureLod(cloth,q,lod).rgb;
    reflected+=.24*(textureLod(cloth,q+delta,lod).rgb+textureLod(cloth,q-delta,lod).rgb);
    reflected+=.06*(textureLod(cloth,q+2.*delta,lod).rgb+textureLod(cloth,q-2.*delta,lod).rgb);
    float fresnel=.036+.81*pow(1.-clamp(dot(v,n),0.,1.),5.);
    float weight=fresnel*(.38+.39*polish);
    return mix(light,reflected,weight);
}

// Off-axis reflection of the live scene in the clear coat. Spread the
// reflection along the viewing direction at grazing angles. A wet patch
// smooths the grain, while its curved perimeter redirects the image.
uniform bool tableMirror,stoneMirror;
vec3 finishReflection(vec3 diffuseLight,float wet,bool mineral){
    float plane=mineral?.94:.74;
    vec2 size=mineral?vec2(5.,.72):vec2(.74,1.56);
    vec2 st=(P.xy-(mineral?vec2(-1.85,2.22):vec2(.54,-.78)))/size;
    float z=textureLod(cloth,st,0.).a;
    float height=z>plane ? z-plane : 1.5;
    float distanceEye=max(.005,eye.z-plane);
    float lever=distanceEye*height/(distanceEye+height);
    float cosine=clamp(v.z,.05,1.);
    float satin=smoothstep(25.,146.,rough);
    float blur=lever*mix(mineral?mix(.175,.057,satin):mix(.32,.14,satin),.008,wet);
    float lod=clamp(log2(max(1.,blur*float(textureSize(cloth,0).x)/size.x)),0.,6.);
    vec2 axis=normalize(v.xy+vec2(.00001,0.));
    vec2 stretch=axis*blur*min(2.8,1./cosine-1.)*.56/size;
    vec2 q=st+lever*n.xy*mix(.36,1.78,wet)/size;
    vec4 reflection=.4*textureLod(cloth,q,lod);
    reflection+=.24*(textureLod(cloth,q+stretch,lod)+textureLod(cloth,q-stretch,lod));
    reflection+=.06*(textureLod(cloth,q+2.*stretch,lod)+textureLod(cloth,q-2.*stretch,lod));
    float f0=mix(.04,.021,wet);
    float f=f0+(1.-f0)*pow(1.-clamp(dot(n,v),0.,1.),5.);
    float strength=mix((mineral?.54:.39)+.31*satin,.94,wet);
    return mix(diffuseLight,reflection.rgb,f*strength);
}

// The four pieces around the sink share bedding planes. Project through
// the slab at an angle so veins continue down rounded edges and cutouts.
void quartzite(vec2 p,float px,inout float h){
    vec2 axis=mat2(.91,-.415,.415,.91)*p;
    float cloud=paperNoise(axis*vec2(2.7,5.1));
    float mist=paperNoise(p*14.)+.42*paperNoise(p*36.);
    float crystal=paperNoise(p*293.)*(1.-smoothstep(.0017,.005,px))+
                  .51*paperNoise(p*617.)*(1.-smoothstep(.00081,.0024,px));
    float fine=paperNoise(p*1120.)*(1.-smoothstep(.00032,.0014,px));
    float coarse=paperNoise(p*79.)+.48*paperNoise(p*158.);
    float fault=axis.y+.135*cloud+.024*mist+.005*coarse+.0017*crystal;
    float band=paperNoise(vec2(axis.x*2.8,fault*19.));
    float seam=paperNoise(vec2(axis.x*3.1,fault*7.6));
    float d=abs(seam-.082)*.14;
    float width=.00062+.00155*smoothstep(-.24,.31,coarse+.5*mist);
    // Use the projected footprint even on bevel quads that straddle the
    // slab mask. Derivatives of a conditional vein sample are undefined.
    float aa=px;
    float vein=1.-smoothstep(.0,width+aa,d);
    vein*=min(1.,width/aa)*smoothstep(-.13,.36,cloud+mist+.38*crystal);
    float halo=exp(-d*88.)*smoothstep(-.34,.37,cloud+.54*coarse);
    float quartz=smoothstep(.08,.42,band+.31*mist+.3*coarse);
    float mica=smoothstep(.38,.63,crystal+.58*fine+.19*mist)*(1.-smoothstep(.001,.004,px));
    float grainLight=.13*cloud+.095*mist+.103*coarse+.105*crystal+.12*fine;
    base*=vec3(1.,.994,.98)*(1.+grainLight)+vec3(.072,.098,.139)*quartz;
    base*=1.-vec3(.28,.33,.37)*vein-vec3(.10,.14,.17)*halo-.36*mica;
    rough=clamp(86.+28.*mist+47.*quartz-28.*mica+39.*crystal,34.,152.);
    h=.000012*coarse+.000009*crystal+.000005*fine-.000013*vein-.000008*mica;
}
