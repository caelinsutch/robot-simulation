#version 410 core
in vec3 pos;
in vec2 foldSlope;
out vec2 horizon;
flat out int linenPanel;
in vec4 compressionField;
in float fabricBlock;
out float localBlock;
out vec4 shortening;
in vec4 normal;
out float visibility;
in vec2 tex;
uniform mat4 model,vp,basketPose;
uniform int pad;
uniform vec3 ball;
uniform sampler2D compression;
out vec3 P,N,rest;
out vec2 uv;

// The six spring grids share one texture. Clamp inside each panel.
vec3 cushionOffset(vec3 p){
    int panel=pad==6?(p.y<-.695?0:1):pad;
    float center=-1.14+.89*float(panel%3);
    bool seat=panel<3;
    float row=seat?(p.x+2.95)/.7:(p.z-.55)/.52;
    vec2 st=vec2(clamp((p.y-center)/.88+.5,.1,.9),
                 (float(panel)+clamp(row,.125,.875))/6.);
    float skin=seat?smoothstep(.37,.535,p.z):smoothstep(-3.13,-2.91,p.x+.16*(p.z-.747));
    float press=textureLod(compression,st,0.).r;
    vec3 offset=seat?vec3(0.,0.,-skin*press):vec3(-skin*press,0.,0.);
    // Displaced filling pushes the boxing outward. Limit lateral spread to
    // half the free gap, and leave the actual loaded face on the spring grid.
    float width=(p.y-center)/.44;
    float belt=4.*skin*(1.-skin)*max(0.,press);
    offset.y+=.019*belt*sign(width)*smoothstep(.78,1.,abs(width));
    if(seat)offset.x+=.195*belt*smoothstep(-2.36,-2.252,p.x);
    else offset.z+=.126*belt*smoothstep(.973,1.066,p.z);
    return offset;
}
void main(){
    horizon=foldSlope;
    // Keep helper fragments on the same weave path at the cut edge.
    // Interpolated UVs can extend below zero outside a triangle.
    linenPanel=int(tex.x>=0.);
    shortening=compressionField;
    localBlock=fabricBlock;
    P=(model*vec4(pos,1)).xyz;
    rest=pad>=0?P:pos;
    N=mat3(model)*normal.xyz;
    visibility=normal.w;
    if(pad>=0){
        // Transform normal covectors by the cofactor of the displacement
        // Jacobian, including the shoulder expansion in the side panels.
        vec3 h=vec3(.024,0.,0.);
        vec3 a=h*2.+cushionOffset(P+h)-cushionOffset(P-h);
        vec3 b=h.yxz*2.+cushionOffset(P+h.yxz)-cushionOffset(P-h.yxz);
        vec3 c=h.yzx*2.+cushionOffset(P+h.yzx)-cushionOffset(P-h.yzx);
        N=normalize(N.x*cross(b,c)+N.y*cross(c,a)+N.z*cross(a,b));
        P+=cushionOffset(P);
        // The spring field is coarser than the round impactor. Conform the
        // skin inside the actual contact patch, with a soft 3 mm transition.
        vec3 delta=P-ball;
        float distanceToBall=length(delta);
        if(distanceToBall<.1235&&distanceToBall>.00001){
            vec3 radial=delta/distanceToBall;
            float overlap=.12045-distanceToBall;
            float weight=smoothstep(-.003,.003,overlap);
            float push=max(0.,overlap)+.00075*pow(max(0.,1.-abs(overlap)/.003),2.);
            P+=radial*push;
            N=normalize(mix(N,-radial,weight));
        }
    }
    if(pad==-2 && tex.x>=0.){
        // The rigid basket underside and weight compress the exposed pile.
        // Taper the deformation into the uncompressed field over two rows.
        vec3 q=transpose(mat3(basketPose))*(P-basketPose[3].xyz);
        vec2 edge=abs(mat2(.973666,.227978,-.227978,.973666)*q.xy)-vec2(.272,.194);
        float d=max(0.,length(max(edge,0.))-.066);
        float weight=1.-smoothstep(.0,.035,d);
        float sink=weight*clamp(q.z+.116,0.,.007)*smoothstep(-.65,-.18,-q.z);
        vec2 delta=P.xy-ball.xy;
        float depth=clamp(P.z-ball.z+.12,0.,.008);
        float w=exp(-dot(delta,delta)/(.00033+.17*depth));
        N=normalize(N-vec3(delta*depth*w*2./(.00033+.17*depth),0.));
        P.z=max(.0001,P.z-max(sink,depth*w));
    }
    uv=tex;
    gl_Position=vp*vec4(P,1);
}
