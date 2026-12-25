#version 410 core
uniform float beamWeight;
uniform sampler2D fixedPosition,fixedColor,livePosition,liveColor;
uniform vec3 grid;
uniform vec2 tiles;
uniform int reach;
uniform float spacing,area;
flat out vec3 source,axis,flux;
flat out vec2 tile;
flat out float layer;

void main(){
    // One point per depth slice for each intercepted light path. Scatter
    // at the new patch and subtract at the old patch on the baked room.
    int depth=2*reach+1;
    int sampleID=gl_VertexID/(depth*2);
    ivec2 size=textureSize(livePosition,0);
    ivec2 ij=ivec2(sampleID%size.x,sampleID/size.x);
    vec4 fixedP=texelFetch(fixedPosition,ij,0);
    vec4 liveP=texelFetch(livePosition,ij,0);
    bool add=(gl_VertexID/depth)%2==0;
    gl_Position=vec4(2.,2.,0.,1.);
    if(liveP.x>=3.99 || liveP.x>=fixedP.x-.001 || (!add && fixedP.x>=3.99))return;
    vec4 p=add?liveP:fixedP;
    vec4 c=add?texelFetch(liveColor,ij,0):texelFetch(fixedColor,ij,0);
    vec2 st=vec2(p.w,c.w);
    float r2=dot(st,st);
    axis=vec3(r2-1.,2.*st)/(1.+r2);
    source=p.xyz;
    vec3 cell=source/spacing+vec3(grid.xy*.5,0.);
    layer=floor(cell.z)+float(gl_VertexID%depth-reach);
    if(layer<0.||layer>=grid.z)return;
    tile=vec2(mod(layer,tiles.x),floor(layer/tiles.x));
    // Projected texel area already includes the solar incidence cosine.
    flux=(add?1.:-1.)*c.rgb*vec3(2.95,2.02,1.12)*beamWeight*area/3.14159265;
    // Rasterize only the disk that can reach this slice. Snap the
    // centre to the grid, then use the exact source in the fragment.
    float dz=floor(cell.z)+float(gl_VertexID%depth-reach)+.5-cell.z;
    float extent=sqrt(max(0.,float(reach*reach)-dz*dz));
    if(any(greaterThan(abs(cell.xy-.5*grid.xy),.5*grid.xy+extent)))return;
    vec2 xy=clamp(floor(cell.xy)+.5,vec2(.5),grid.xy-.5);
    gl_PointSize=2.*ceil(extent)+1.;
    gl_Position=vec4((tile+xy/grid.xy)/tiles*2.-1.,0.,1.);
}
