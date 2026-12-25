#version 410 core
uniform sampler2D positions,directions,powers;
uniform vec3 grid;
uniform vec2 tiles;
uniform int reach;
uniform float spacing,fineSpacing,fineLayers;
uniform vec3 fineOrigin;
uniform bool fine;
flat out vec3 source,axis,flux;
flat out vec2 tile;
flat out float layer;
void main(){
    int depth=2*reach+1;
    int idx=gl_VertexID/depth;
    int width=textureSize(positions,0).x;
    ivec2 ij=ivec2(idx%width,idx/width);
    flux=texelFetch(powers,ij,0).rgb;
    gl_Position=vec4(2.,2.,0.,1.);
    if(max(max(flux.x,flux.y),flux.z)<1.e-7)return;
    source=texelFetch(positions,ij,0).xyz;
    axis=texelFetch(directions,ij,0).xyz;
    vec3 cell=(fine?(source-fineOrigin)/fineSpacing:source/spacing)+vec3(grid.xy*.5,0.);
    layer=floor(cell.z)+float(gl_VertexID%depth-reach);
    if(layer<0.||layer>=(fine?fineLayers:grid.z))return;
    if(fine)layer+=grid.z;
    tile=vec2(mod(layer,tiles.x),floor(layer/tiles.x));
    // Rasterize only the disk that can reach this slice. Snap the
    // centre to the grid, then use the exact source in the fragment.
    float dz=floor(cell.z)+float(gl_VertexID%depth-reach)+.5-cell.z;
    float extent=sqrt(max(0.,float(reach*reach)-dz*dz));
    if(any(greaterThan(abs(cell.xy-.5*grid.xy),.5*grid.xy+extent)))return;
    vec2 xy=clamp(floor(cell.xy)+.5,vec2(.5),grid.xy-.5);
    gl_PointSize=2.*ceil(extent)+1.;
    gl_Position=vec4((tile+xy/grid.xy)/tiles*2.-1.,0.,1.);
}
