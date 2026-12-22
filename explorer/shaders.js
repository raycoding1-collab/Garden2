// Rainlight explorer - GLSL. One lighting model for every surface:
// light baked in Cycles (day + blue hour) + live sun with shadows + image based reflections.
export const COMMON = /* glsl */`
precision highp float; precision highp int; precision highp sampler2D;
#ifndef TAPS
#define TAPS 5
#endif
uniform float uTime, uMix, uDayMax, uNightMax, uSunOn, uLod, uJit;
uniform vec3 uCam, uSun, uSunCol;
uniform mat4 uSunMat;
uniform sampler2D uShadow, uEnv, uNoise;
const float PI = 3.14159265;
vec4 nz(vec2 p){ return texture(uNoise, p); }
float n3(vec3 p){                     // cheap 3D value noise from a 2D tile
  float z = floor(p.z), f = p.z - z; f = f*f*(3.-2.*f);
  vec2 a = p.xy/256. + z*vec2(.1371,.3217), b = p.xy/256. + (z+1.)*vec2(.1371,.3217);
#ifdef FS                               // explicit gradients: the jump between slices must not pick a blurry mip
  vec2 gx = dFdx(p.xy)/256., gy = dFdy(p.xy)/256.;
  return mix(textureGrad(uNoise,a,gx,gy).x, textureGrad(uNoise,b,gx,gy).x, f);
#else
  return mix(textureLod(uNoise,a,0.).x, textureLod(uNoise,b,0.).x, f);
#endif
}
float v3(vec3 p, float px){           // even value noise: one feature per unit in every direction; px = units per pixel
  float z = floor(p.z), f = p.z - z, l = log2(max(px*2.,.01)); f = f*f*(3.-2.*f);
  vec2 a = p.xy/128. + z*vec2(.1371,.3217);
  return mix(textureLod(uNoise,a,l).w, textureLod(uNoise,a+vec2(.1371,.3217),l).w, f);
}
float f3(vec3 p, float px){ return v3(p,px)*.60+v3(p*2.6+7.,px*2.6)*.40; }
float ign(vec2 p){ return fract(52.9829189*fract(dot(p, vec2(.06711056,.00583715)))); }
vec2 eqUV(vec3 d){ return vec2(atan(d.x, d.y)/(2.*PI)+.5, asin(clamp(d.z,-1.,1.))/PI+.5); }
vec3 env(vec3 d, float rough){ return textureLod(uEnv, eqUV(d), rough*6.5).rgb; }
float sunVis(vec3 w, vec2 fc){
  if(uSunOn < .01) return 0.;
  vec4 s = uSunMat*vec4(w,1.); vec3 c = s.xyz*.5+.5;
  if(any(lessThan(c.xy, vec2(0.))) || any(greaterThan(c.xy, vec2(1.)))) return 0.;
  // the sun is 0.8 degrees wide: the further the blocker, the softer the edge (1 texel is about 2.2 cm)
  float a = (ign(fc)+uJit)*6.283, px = 1./float(textureSize(uShadow,0).x), gap = 0., hit = 0., v = 0.; vec2 r = vec2(cos(a), sin(a))*5.*px;
  for(int i=0;i<4;i++){ float d = c.z-texture(uShadow, c.xy+r).r; if(d>.0011){ gap += d; hit += 1.; } r = vec2(-r.y, r.x)*.86; }
  if(hit < .5) return uSunOn;
  float wide = clamp(gap/hit*80., .9, 7.), bias = .0006+wide*.00009; wide *= px;
  for(int i=0;i<TAPS;i++){ float q = sqrt((float(i)+.5)/float(TAPS)), h = a+float(i)*2.39996; v += step(c.z-bias, texture(uShadow, c.xy+vec2(cos(h),sin(h))*q*wide).r); }
  return uSunOn*v/float(TAPS);     // fades with the setting sun
}
float ggx(float nh, float a){ float a2=a*a, d=nh*nh*(a2-1.)+1.; return a2/(PI*d*d); }
vec3 shade(vec3 base, vec3 N, vec3 V, vec3 P, float rough, float metal, float spec, vec3 bake, float vis){
  vec3 f0 = mix(vec3(.08*spec), base, metal), dif = base*(1.-metal);
  float nl = max(dot(N,uSun),0.), nv = max(dot(N,V),.03);
  vec3 H = normalize(uSun+V); float nh = max(dot(N,H),0.), vh = max(dot(V,H),0.), a = max(rough*rough,.02);
  vec3 F = f0+(1.-f0)*pow(1.-vh,5.);
  float k = a*.5, G = 1./mix(4.*nl*nv+1e-3, 1., k);
  vec3 sun = uSunCol*nl*vis*(dif/PI + F*min(ggx(nh,a)*G*.25,12.));
  vec3 Fe = f0+(max(vec3(1.-rough),f0)-f0)*pow(1.-nv,5.);
  float occ = clamp(dot(bake,vec3(.33))*1.4, .12, 1.);
  return dif*bake + sun + env(reflect(-V,N), rough)*Fe*occ;
}
`;

export const VERT = /* glsl */`
${COMMON}
in vec3 position; in vec3 normal; in vec2 uv; in vec4 col;
#ifdef INST
in mat4 instanceMatrix; in vec4 iDay; in vec4 iNight; 
#else
in vec4 day; in vec4 night;
#endif
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
out vec3 vP, vN, vBake; out vec2 vUv; out vec3 vCol; out float vRnd;
void main(){
  vec4 p = vec4(position,1.); vec3 n = normal; vRnd = 0.;
#ifdef INST
  mat4 im = instanceMatrix; p = im*p; n = mat3(im)*n; vRnd = fract(dot(im[3].xyz, vec3(12.989,78.233,37.719)));
  vec3 d = iDay.rgb*iDay.rgb*uDayMax, g = iNight.rgb*iNight.rgb*uNightMax;
  #ifdef WIND
  float h = length(position)*.5; float t = uTime*.9 + im[3].x*.35 + im[3].y*.27;
  vec2 sway = vec2(sin(t)+.5*sin(t*2.3+position.z), cos(t*.8)+.5*sin(t*1.9+position.x*2.));
  p.xy += sway*.012*min(h,3.)*(1.+.6*sin(uTime*2.7+dot(position,vec3(3.,5.,2.)))*.5);
  #endif
#else
  p = modelMatrix*p; n = mat3(modelMatrix)*n;
  vec3 d = day.rgb*day.rgb*uDayMax, g = night.rgb*night.rgb*uNightMax;
#endif
  vBake = mix(d, g, uMix); vP = p.xyz; vN = n; vUv = uv; vCol = col.rgb*col.rgb;
  gl_Position = projectionMatrix*viewMatrix*p;
#ifdef SUNPASS
  gl_Position = uSunMat*p;
#endif
}`;

// per-material albedo / roughness, matching the Cycles node graphs
export const SURF = {
  leaf: `
    float ac = abs(vUv.x-.5); float rib = 1.-min(ac*20.,1.);
    float side = pow(.5+.5*sin((vUv.y-ac*.55)*70.),5.)*.18;
    base = vCol*(.8+.45*vRnd); base = mix(base, base*vec3(1.12,1.,.86), vRnd);
    base *= mix(1., 1.7, max(rib,side)*.5); rough=.45; spec=.4; leafy=.44;`,
  leaf_waxy: `rough=.34;`,
  plain: `base=vCol; rough=.7; spec=.35;`,
  timber: `
    float lam=vUv.x/.042, id=floor(lam); float r=nz(vec2(id*.137,.31)).y; vec2 q=vec2(vUv.x*2.2, vUv.y*.022+r*3.7);
    float g=nz(q).x*.6+nz(q*vec2(3.,2.3)+.4).z*.4; base=mix(vec3(.285,.165,.080),vec3(.53,.355,.195),smoothstep(.3,.7,g));
    base*=mix(.76,1.12,r); base*=1.-.35*step(.955,fract(lam)); rough=.42+.12*g; spec=.7;`,
  timber_dark: `float g=nz(vec2(vUv.x*2.,vUv.y*.03)).x; base=mix(vec3(.16,.085,.042),vec3(.30,.17,.085),g); rough=.42; spec=.7;`,
  deck: `float pl=vUv.y/.145, r=nz(vec2(floor(pl)*.173,.7)).x; float g=nz(vec2(vUv.x*.04+r*3.,vUv.y*2.4)).x;
    base=mix(vec3(.21,.125,.066),vec3(.34,.215,.115),g)*mix(.65,1.25,r); base*=smoothstep(.0,.07,fract(pl))*.9+.1; rough=.45; spec=.8;`,
  white: `base=mix(vec3(.72,.70,.665),vec3(.80,.785,.75),n3(P*.9)); rough=.34; spec=.9;`,
  steel: `base=vec3(.42); metal=.9; rough=.34;`,
  bronze: `base=vec3(.60,.40,.215); metal=1.; rough=.24;`,
  rock: `
    float px=length(fwidth(P)), near=1.-smoothstep(.006,.022,px), mid=1.-smoothstep(.02,.07,px);      // detail fades before it can shimmer
    float w=v3(P*.55,px*.55), ly=n3(vec3(w*2.6, 3., (P.z+w*.35)*2.6))*.55+n3(vec3(w*6., 9., (P.z+w*.2)*7.5))*.45;
    base=mix(vec3(.034,.033,.031),vec3(.088,.082,.073),smoothstep(.26,.44,ly)); base=mix(base,vec3(.165,.150,.128),smoothstep(.44,.58,ly)); base=mix(base,vec3(.250,.222,.183),smoothstep(.58,.78,ly));
    float mott=f3(P*3.1+11.,px*3.1), fine=.5, grit=.5; vec3 bump=(vec3(v3(P*4.,px*4.),v3(P*4.+19.,px*4.),mott)-.5)*.45;
    if(mid>.01){ vec3 q=vec3(f3(P*13.,px*13.),v3(P*15.+19.,px*15.),v3(P*15.+37.,px*15.)); fine=mix(.5,q.x,mid); bump+=(q-.5)*.50*mid; }
    if(near>.01){ vec3 q=vec3(v3(P*70.,px*70.),v3(P*52.+19.,px*52.),v3(P*52.+37.,px*52.)); grit=mix(.5,q.x,near); bump+=(q-.5)*.36*near; }
    base*=(.55+.9*mott)*(.55+.9*fine)*(.80+.4*grit); base=mix(base,base*vec3(1.16,.98,.80),smoothstep(.5,.8,w));
    float up=N.z; N=normalize(N+bump); float pat=f3(P*vec3(1.5,1.5,1.)+31.,px*1.5)+.18*(fine-.5);
    float mk=max(smoothstep(.25,.75,up)*smoothstep(.34,.54,pat),smoothstep(.60,.74,pat)*.85);
    base=mix(base,mix(vec3(.018,.048,.009),vec3(.085,.165,.024),fine)*(.55+.9*grit)*(.6+.8*mott),mk); base*=1.25; rough=mix(.34+w*.4,.95,mk); spec=mix(.45,.12,mk);`,
  moss: `float px=length(fwidth(P)), near=1.-smoothstep(.006,.022,px), mid=1.-smoothstep(.02,.07,px), clump=f3(P*2.6,px*2.6), tuft=.5, fuzz=.5; vec3 bump=(vec3(v3(P*6.,px*6.),v3(P*6.+19.,px*6.),clump)-.5)*.55;
    if(mid>.01){ vec3 q=vec3(f3(P*17.,px*17.),v3(P*24.+19.,px*24.),v3(P*24.+37.,px*24.)); tuft=mix(.5,q.x,mid); bump+=(q-.5)*.6*mid; }
    if(near>.01){ vec3 q=vec3(v3(P*85.,px*85.),v3(P*85.+23.,px*85.),.5); fuzz=mix(.5,q.x,near); bump+=(q-.5)*.5*near; }
    base=mix(vec3(.016,.044,.008),vec3(.095,.185,.026),clamp(clump*.55+tuft*.75-.15,0.,1.))*(.55+.9*fuzz)*vCol; base=mix(base,base*vec3(1.5,1.12,.7),smoothstep(.5,.75,v3(P*.9+21.,px*.9))*.6); rough=.95; spec=.1; N=normalize(N+bump);`,
  terrain: `float f=n3(P*13.)*.6+n3(P*37.)*.4; base=mix(mix(vec3(.014,.010,.007),vec3(.06,.042,.026),f),mix(vec3(.020,.052,.009),vec3(.110,.205,.027),f),smoothstep(.40,.54,n3(P*.8))); rough=.95; spec=.1;`,
  soil: `base=mix(vec3(.012,.009,.006),vec3(.055,.038,.024),n3(P*12.)); rough=.95; spec=.1;`,
  terrazzo: `vec2 q=abs(N.z)>.5?P.xy:abs(N.x)>abs(N.y)?P.yz:P.xz; vec4 c=nz(q*.55+P.z*.1); vec4 c2=nz(q*1.9); base=mix(vec3(.60,.57,.52),vec3(.70,.67,.62),n3(P*1.3));
    base=mix(base,mix(vec3(.20,.17,.14),vec3(.80,.76,.70),step(.5,c.w)),smoothstep(.70,.76,c2.y)*.55); rough=.20+.14*c.z; spec=1.;`,
  paver: `vec4 c2=nz(P.xy*1.5); base=mix(vec3(.40,.37,.33),vec3(.52,.485,.43),n3(P*1.1)); base*=.88+.24*c2.y; rough=.36; spec=.9;`,
  coping: `vec4 c2=nz(P.xy*2.3+P.z); base=mix(vec3(.62,.60,.56),vec3(.72,.70,.66),n3(P*1.2)); base*=.94+.12*c2.y; rough=.28; spec=.9;`,
  glow_wall: `
    float room=floor(vUv.x/4.8), r=nz(vec2(room*.171,.13)).x, h=clamp(vUv.y/5.,0.,1.);
    float mull=step(.06,fract(vUv.x/.8)), shelf=step(.10,fract(vUv.y/.62)), goods=mix(.18,1.,smoothstep(.4,.62,nz(vec2(vUv.x*.045,vUv.y*.012)).x));
    base=vec3(.05,.04,.032); rough=.1; spec=1.;
    emit=mix(vec3(1.,.5,.2),vec3(1.,.68,.4),r)*(.25+.75*r)*(.3+pow(h,2.2))*mull*goods*(.25+.75*shelf)*mix(1.1,3.6,uMix);`,
  ceiling: `base=vec3(.045,.034,.026); rough=.8; spec=.3;`,
  city: `float fl=step(.3,fract(P.z/3.9)); float r=nz(floor(vec2(dot(P.xy,vec2(.7,.7))/4.,P.z/3.9))*.0913).x; base=mix(vec3(.5,.53,.55),vec3(.24,.3,.34),fl); rough=.35; emit=vec3(1.,.7,.42)*fl*step(.60,r)*uMix*.9;`,
  ground_ext: `base=mix(vec3(.030,.065,.016),vec3(.075,.125,.032),n3(P*.09)); rough=.95; spec=.1;`,
  led_warm: `emit=vec3(1.,.62,.3)*mix(4.,20.,uMix);`,
  led_line: `emit=vec3(1.,.74,.46)*mix(7.,12.,uMix);`,
  led_pool: `emit=vec3(.2,.85,.8)*mix(1.6,6.,uMix);`,
  lamp: `emit=vec3(1.,.7,.4)*mix(14.,40.,uMix);`
};

export const FRAG = surf => /* glsl */`
#define FS
${COMMON}
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd;
layout(location=0) out vec4 o;
void main(){
  vec3 V=normalize(uCam-vP), N=normalize(vN), P=vP; if(!gl_FrontFacing) N=-N;
#ifdef FACEV
  if(dot(N,V)<0.) N=-N;
#endif
  vec3 base=vec3(.5), emit=vec3(0.); float rough=.5, metal=0., spec=.5, leafy=0.;
  ${surf}
  float vis = sunVis(vP + N*.04 + uSun*.03, gl_FragCoord.xy);
  vec3 bk = vBake;
#ifdef INST
  bk *= .52+.48*N.z*.9+.12;                    // probes face up: undersides see less light
  bk = max(bk, vBake*.30);
#endif
  vec3 lit = shade(base*(1.-leafy), N, V, P, rough, metal, spec, bk, vis);
  if(leafy>0.){                                // light glowing through the blade
    vec3 tr = min(base*vec3(1.9,1.7,.75),vec3(1.))*leafy;
    lit += tr*(uSunCol*max(dot(-N,uSun),0.)*vis/PI + vBake*.62);
  }
  o = vec4(lit+emit, 1.);
}`;

export const SHADOW_FRAG = `precision highp float; out vec4 o; void main(){ o=vec4(1.); }`;

export const WATER_FRAG = /* glsl */`
${COMMON}
uniform sampler2D uRefl; uniform mat4 uReflMat; uniform float uReflOn; uniform vec4 uImpact[4];
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){
  vec3 V=normalize(uCam-vP); vec2 p=vP.xy; float far=length(uCam-vP);
  vec2 g=(nz(p*.045+uTime*.006).xy-.5)+(nz(p*.13-uTime*vec2(.011,.007)).zy-.5)*.8+(nz(p*.41+uTime*.021).yx-.5)*.35;
  g*=.13;
  for(int i=0;i<4;i++){ vec2 d=p-uImpact[i].xy; float r=length(d)+1e-3; float w=exp(-r/6.)*uImpact[i].z; g+=d/r*cos(r*5.2-uTime*5.)*w*.16; }
  g*=mix(1.,.35,smoothstep(12.,60.,far));
  vec3 N=normalize(vec3(g,1.)); float nv=max(dot(N,V),.02), F=.02+.98*pow(1.-nv,5.);
  vec3 R=reflect(-V,N); R.z=abs(R.z);
  vec3 refl=env(R,.02);
  if(uReflOn>.5){ vec4 c=uReflMat*vec4(vP+vec3(N.xy*min(far*.25,3.5),0.),1.); vec3 pr=texture(uRefl,c.xy/c.w).rgb; refl=pr; }
  float vis=sunVis(vP+vec3(0.,0.,.05),gl_FragCoord.xy);
  vec3 H=normalize(uSun+V); float s=pow(max(dot(N,H),0.),900.)*60.;
  vec3 body=mix(vec3(.010,.030,.022),vec3(.012,.055,.055),uMix)*(1.+3.*vis)*mix(1.,.4,smoothstep(30.,36.,length(p)));
  body+=vec3(.010,.085,.082)*uMix*(.35+.65*nz(p*.03).x)*smoothstep(36.,30.,length(p));     // lagoon lights
  o=vec4(body*(1.-F)+refl*F+uSunCol*vis*s*F, mix(.86,1.,F));
}`;

export const FALL_FRAG = /* glsl */`
${COMMON}
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){
  float d=sqrt(vCol.r), sp=uTime*.34; vec2 u=vUv;
  u.x+=(nz(vec2(u.x*.03,u.y*.012-sp*.25)).x-.5)*.5;
  float a=nz(vec2(u.x*.42,u.y*.016-sp*.42)).x, b=nz(vec2(u.x*2.3,u.y*.045-sp*.62)).y, c=nz(vec2(u.x*1.05,u.y*.13-sp*.95)).z;
  float k=a*.44+b*.32+c*.26, lo=.65-.21*d, al=smoothstep(lo-.08,lo+.30,k);
  al=max(al,.42*smoothstep(.30,.62,a*.6+c*.4))*clamp(d*1.35,0.,1.);     // thin sheet between the strands
  if(vP.x<-20. && vP.y>0. && atan(vP.y,-vP.x)<.4 && vP.z>4.28) al*=smoothstep(6.5,7.1,vP.z);     // one side stream runs inside the rock here
  float vis=sunVis(vP,gl_FragCoord.xy);
  vec3 light=mix(vec3(.80,.85,.87),vec3(.40,.51,.58),uMix)+uSunCol*vis*.14;
  vec3 V=normalize(uCam-vP);
  o=vec4(mix(vec3(.50,.64,.68),vec3(.96),smoothstep(.36,.62,b))*light, al*.80);
}`;

export const FOAM_FRAG = /* glsl */`
${COMMON}
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){ float f=vCol.r; float n=nz(vP.xy*.12+uTime*.02).x*.6+nz(vP.xy*.4-uTime*.035).y*.4;
  o=vec4(mix(vec3(1.),vec3(.6,.8,.9),uMix), smoothstep(.55-.35*sqrt(f),.95,n)*smoothstep(0.,.8,f)*.6); }`;

export const GLASS_FRAG = /* glsl */`
${COMMON}
uniform float uTint; uniform sampler2D uSkyD, uSkyN;
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN); if(dot(N,V)<0.)N=-N; float F=.04+.96*pow(1.-max(dot(N,V),0.),5.); F*=.8;
  vec3 R=reflect(-V,N), c=env(R,.03);
  if(dot(uCam.xy,uCam.xy)>1500.){               // seen from outside, the glass mirrors sky and park
    vec2 q=vec2(atan(R.x,R.y)/(2.*PI)+.5,clamp(asin(clamp(R.z,-1.,1.))/(.5*PI),.004,.998)); vec3 a=textureLod(uSkyD,q,0.).rgb, b=textureLod(uSkyN,q,0.).rgb;
    c=mix(a*a,b*b,uMix)*3.*mix(.12,1.,smoothstep(-.02,.10,R.z)); }
  float s=pow(max(dot(reflect(-V,N),uSun),0.),1500.)*uSunOn; c+=uSunCol*s*6.;
  o=vec4(c*F+vec3(.55,.75,.70)*.012, F*.75+uTint+s); }`;

export const DROP_FRAG = /* glsl */`
${COMMON}
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){ vec3 V=normalize(uCam-vP),N=normalize(vN); float F=.04+.96*pow(1.-max(dot(N,V),0.),4.);
  vec3 c=env(refract(-V,N,.69),.02)*.85*(1.-F)+env(reflect(-V,N),.02)*F; float s=pow(max(dot(reflect(-V,N),uSun),0.),180.);
  o=vec4(c+uSunCol*s*3.*uSunOn+vec3(1.,.75,.5)*uMix*.25,1.); }`;

export const SKY_FRAG = /* glsl */`
${COMMON}
uniform sampler2D uSkyD, uSkyN;
in vec3 vP, vN, vBake; in vec2 vUv; in vec3 vCol; in float vRnd; layout(location=0) out vec4 o;
void main(){
  vec3 d=normalize(vP-uCam); vec2 q=vec2(atan(d.x,d.y)/(2.*PI)+.5, clamp(asin(clamp(d.z,-1.,1.))/(.5*PI),.004,.998));
  vec3 day=textureLod(uSkyD,q,0.).rgb, ng=textureLod(uSkyN,q,0.).rgb; day*=day*3.; ng*=ng*3.;     // upper half of the renderer's own sky
  float s=max(dot(d,uSun),0.); day+=vec3(1.,.85,.6)*(pow(s,900.)*14.+pow(s,24.)*.25);
  o=vec4(mix(day,ng,uMix),1.);
}`;

export const MIST_VERT = /* glsl */`
${COMMON}
in vec2 corner; in vec3 spot; in vec4 seed; uniform mat4 viewMatrix, projectionMatrix; out vec2 vC; out float vA; out float vS; out float vD;
void main(){ float t=fract(uTime*seed.w*.06+seed.x); vec3 p=spot+vec3((seed.y-.5)*3.2*t,(seed.z-.5)*3.2*t,t*2.6*seed.w);
  vec4 v=viewMatrix*vec4(p,1.); v.xy+=corner*(1.8+3.7*t); vC=corner; gl_Position=projectionMatrix*v; vA=sin(t*3.1416)*smoothstep(1.,4.5,-v.z); vS=seed.x*6.28; vD=-v.z; }`;
export const MIST_FRAG = /* glsl */`
${COMMON}
in vec2 vC; in float vA; in float vS; in float vD; uniform sampler2D uDepth; uniform mat4 projectionMatrix; layout(location=0) out vec4 o;
void main(){ vec2 p=vC; float r=length(p)*2.; float n=nz(p*.09+vS).x;
  float z=texture(uDepth,gl_FragCoord.xy/vec2(textureSize(uDepth,0))).r*2.-1., behind=projectionMatrix[3][2]/(z+projectionMatrix[2][2])-vD;     // metres of air behind the puff
  o=vec4(mix(vec3(1.0,1.02,1.0),vec3(.45,.62,.75),uMix),pow(max(1.-r,0.),1.6)*vA*.075*(.4+1.2*n)*smoothstep(-.3,1.4,behind)); }`;

// ---------------------------------------------------------------- post
export const FSQ = `precision highp float; in vec3 position; out vec2 v; void main(){ v=position.xy*.5+.5; gl_Position=vec4(position.xy,0.,1.); }`;

export const SHAFT_FRAG = /* glsl */`
${COMMON}
uniform sampler2D uDepth; uniform mat4 uInvVP; uniform vec4 uBlob[5]; in vec2 v; out vec4 o;
void main(){
  float z=texture(uDepth,v).r; vec4 w=uInvVP*vec4(v*2.-1.,z*2.-1.,1.); vec3 e=w.xyz/w.w-uCam; float L=length(e); vec3 d=e/L; L=min(L,90.);
  if(d.z>1e-3) L=min(L,max(0.,(40.-uCam.z)/d.z));
  float mu=dot(d,uSun), g=.35, ph=(1.-g*g)/(4.*PI*pow(1.+g*g-2.*g*mu,1.5))+.02;
  const int S=26; float st=L/float(S), j=fract(ign(gl_FragCoord.xy+floor(mod(uTime*60.,8.))*5.588)+uJit), T=1.; vec3 a=vec3(0.);
  vec3 amb=mix(vec3(.036,.052,.058),vec3(.05,.075,.115),uMix);
  for(int i=0;i<S;i++){ vec3 p=uCam+d*(float(i)+j)*st; float den=.0024*(.45+exp(-max(p.z,0.)*.07))*(.5+1.*n3(p*.45+uTime*.03));
    for(int b=0;b<5;b++){ vec3 q=(p-uBlob[b].xyz)/uBlob[b].w; den+=.013*exp(-dot(q,q)); }
    den*=mix(1.,.10,smoothstep(33.,42.,length(p.xy)));     // the open air outside is clear
    vec4 s=uSunMat*vec4(p,1.); vec3 c=s.xyz*.5+.5; float vis=step(c.z-.0008,texture(uShadow,c.xy).r)*step(p.z,41.);
    float k=den*st; a+=T*k*(uSunCol*vis*ph*1.15*uSunOn+amb); T*=exp(-k); }
  o=vec4(a,T);
}`;

export const DOWN_FRAG = `precision highp float; uniform sampler2D t; uniform vec2 px; uniform float thr; in vec2 v; out vec4 o;
void main(){ vec3 c=vec3(0.); for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++){ vec3 s=min(texture(t,v+vec2(x,y)*px).rgb,vec3(30.)); if(thr>0.){float l=max(s.r,max(s.g,s.b)); s*=clamp((l-thr)/max(l,1e-4),0.,1.);} c+=s*(x==0?2.:1.)*(y==0?2.:1.);} o=vec4(c/16.,1.); }`;
export const UP_FRAG = `precision highp float; uniform sampler2D t, b; uniform vec2 px; in vec2 v; out vec4 o;
void main(){ vec3 c=vec3(0.); for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++) c+=texture(t,v+vec2(x,y)*px*1.2).rgb*(x==0?2.:1.)*(y==0?2.:1.); o=vec4(c/16.*.85+texture(b,v).rgb,1.); }`;

export const FINAL_FRAG = /* glsl */`
precision highp float; uniform sampler2D uScene, uShaft, uMist, uBloom; uniform float uExp, uMix, uTime; uniform vec2 uRes; in vec2 v; out vec4 o;
const mat3 I=mat3(.842479062253094,.0423282422610123,.0423756549057051,.0784335999999992,.878468636469772,.0784336,.0792237451477643,.0791661274605434,.879142973793104);
const mat3 O=mat3(1.19687900512017,-.0528968517574562,-.0529716355144438,-.0980208811401368,1.15190312990417,-.0980434501171241,-.0990297440797205,-.0989611768448433,1.15107367264116);
vec3 agx(vec3 x){ x=I*max(x,1e-10); x=clamp((log2(x)+12.47393)/16.500069,0.,1.); x=clamp(.606+(x-.606)*1.16,0.,1.); vec3 a=x*x,b=a*a;
  vec3 y=15.5*b*a-40.14*b*x+31.96*b-6.868*a*x+.4298*a+.1191*x-.00232; y=pow(max(y,0.),vec3(1.04)); float l=dot(y,vec3(.2126,.7152,.0722)); y=l+(y-l)*1.22; return clamp(O*y,0.,1.); }
void main(){
  vec4 s=vec4(0.); vec2 px=2./uRes; for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++) s+=texture(uShaft,v+vec2(x,y)*px*1.5); s/=9.;
  vec4 m=texture(uMist,v); vec3 c=texture(uScene,v).rgb*s.a+s.rgb; c=c*m.a+m.rgb; c+=texture(uBloom,v).rgb*mix(.055,.075,uMix);
  c=agx(c*uExp); vec2 q=v*2.-1.; c*=1.-.13*pow(q.x*q.x*.8+q.y*q.y*.6,1.5); float l=dot(c,vec3(.2126,.7152,.0722));
  c+=pow(1.-l,3.)*vec3(-.006,.002,.008)+l*l*vec3(.012,.004,-.014);
  c+=(fract(52.98*fract(dot(gl_FragCoord.xy+fract(uTime)*61.,vec2(.0671,.00584))))-.5)/160.;
  o=vec4(c,1.);
}`;
