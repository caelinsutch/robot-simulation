#version 410 core
flat in vec3 source,axis,flux;
flat in vec2 tile;
flat in float layer;
uniform vec3 grid;
uniform float spacing,fineSpacing,fineLayers;
uniform vec3 fineOrigin;
uniform vec3 table;
uniform vec2 halfSize;
uniform int reach;
uniform bool contact;
layout(location=0) out vec4 px;
layout(location=1) out vec4 py;
layout(location=2) out vec4 pz;
layout(location=3) out vec4 nx;
layout(location=4) out vec4 ny;
layout(location=5) out vec4 nz;
void main(){
    // Do not let a point straddling the tile boundary write its neighbour.
    if(any(notEqual(floor(gl_FragCoord.xy/grid.xy),tile)))discard;
    bool detailed=layer>=grid.z;
    float stepSize=detailed?fineSpacing:spacing;
    vec3 cell=vec3(gl_FragCoord.xy-(tile+.5)*grid.xy,layer+.5)*stepSize;
    if(detailed)cell+=fineOrigin-vec3(0.,0.,grid.z*fineSpacing);
    vec3 delta=cell-source;
    float d2=dot(delta,delta);
    float radius=float(reach)*stepSize;
    float facing=dot(delta,axis);
    if(facing<=0.||d2>=radius*radius)discard;
    // Thin slab between the upper and lower hemispheres. Use the actual
    // support dimensions, avoiding transmission through the worktop.
    if((source.z-table.z)*(cell.z-table.z)<0.){
        vec2 hit=source.xy+delta.xy*((table.z-source.z)/delta.z);
        if(all(lessThan(abs(hit-table.xy),halfSize)))discard;
    }
    float fade=1.-smoothstep(.22*radius*radius,radius*radius,d2);
    if(!contact){
        // Split the integral continuously between scales, including around
        // the edges of the high-resolution work volume.
        vec3 q=(cell-fineOrigin)/fineSpacing+vec3(.5*grid.xy,0.);
        vec3 edge=min(q,vec3(grid.xy,fineLayers)-q);
        float share=smoothstep(.5,2.,min(edge.x,min(edge.y,edge.z)));
        if(detailed)fade*=share;
        else fade*=1.-share*(1.-smoothstep(.22*pow(float(reach)*fineSpacing,2.),pow(float(reach)*fineSpacing,2.),d2));
    }
    if(contact && any(greaterThan(flux,vec3(0.))))fade*=smoothstep(.000625,.0025,d2);
    // Regularize the point kernel over a cell footprint. The two
    // projected cosines each introduce a factor of inverse distance.
    vec3 power=flux*(facing*fade/(max(d2,1e-8)*(d2+.45*stepSize*stepSize)));
    vec3 a=max(-delta,vec3(0.)), b=max(delta,vec3(0.));
    px=vec4(power*a.x,0.); py=vec4(power*a.y,0.); pz=vec4(power*a.z,0.);
    nx=vec4(power*b.x,0.); ny=vec4(power*b.y,0.); nz=vec4(power*b.z,0.);
}
