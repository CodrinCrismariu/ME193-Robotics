import * as T from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

// The mounted display and the offline movie use the same camera, lights and facial rig.
export async function createPortrait(canvas,url='/professor.glb'){
  const renderer = new T.WebGLRenderer({canvas, antialias:true, powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.65));
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.toneMapping = T.AgXToneMapping;
  renderer.toneMappingExposure = 1.21;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFSoftShadowMap;
  const scene = new T.Scene();
  scene.background = new T.Color(0x203332);
  const generator = new T.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const ibl = generator.fromScene(room, .04);
  scene.environment = ibl.texture;
  scene.environmentIntensity = .35;
  room.dispose();
  generator.dispose();
  scene.add(new T.HemisphereLight(0xfff9f0, 0xb6c0c5, .63));
  const focus = new T.Vector3();
  function light(color, intensity, x, y, z) {
    const l = new T.DirectionalLight(color, intensity);
    l.position.set(x, y, z);
    scene.add(l, l.target);
    return l;
  }
  const key = light(0xffefdf, 3.05, -1.5, 2.52, 2.01);
  key.castShadow=true;key.shadow.mapSize.set(1024,1024);
  Object.assign(key.shadow.camera,{left:-.24,right:.24,top:.24,bottom:-.24,near:.1,far:6});
  key.shadow.camera.updateProjectionMatrix();key.shadow.normalBias=.00045;key.shadow.bias=-.00005;
  key.shadow.intensity=.65;
  light(0xe4effb, .54, 1.7, .28, 1.64);
  light(0xffecd8, 1.24, 1.02, 1.34, -.85);
  const camera = new T.OrthographicCamera(-1,1,1,-1,.005,12);
  const meshes = [], eyes = [], eyelids = [];
  let height=.38, width=.28;
  function resize(){
    const w = canvas.clientWidth, h = Math.max(1,canvas.clientHeight), aspect=w/h;
    const span = Math.max(height*1.09, width*1.1/aspect);
    renderer.setSize(w,h,false);
    camera.left=-span*aspect/2; camera.right=span*aspect/2;
    camera.top=span/2; camera.bottom=-span/2;
    camera.updateProjectionMatrix();
  }
  const observer=new ResizeObserver(resize);observer.observe(canvas);
  function neutral(){for(const m of meshes)m.morphTargetInfluences.fill(0);}
  const g=await new GLTFLoader().loadAsync(url);
  const model=g.scene;scene.add(model);
  model.traverse(o=>{
    if(!o.isMesh)return;
    o.castShadow=true;o.receiveShadow=true;
    if(o.morphTargetInfluences?.length)meshes.push(o);
    const blink=o.morphTargetDictionary?.Blink;
    if(blink!==undefined)eyelids.push({mesh:o,index:blink});
    if(o.material.name==='vincent_eyeball'){
      o.material.roughness=.20;o.material.specularIntensity=.27;
      eyes.push({mesh:o,neutral:o.quaternion.clone()});
    }
    if(o.material.name==='vincent_teeth'){o.material.color.multiply(new T.Color(.74,.70,.62));o.material.envMapIntensity=.09;}
  });
  // The exported head includes a neck. Frame the facial landmarks using the actual skin and hair,
  // independent of deformation bounds (signed morphs otherwise expand a glTF bounding box).
  const bounds=new T.Box3().makeEmpty();
  model.traverse(o=>{
    if(!o.isMesh)return; const pos=o.geometry.getAttribute('position');const v=new T.Vector3();
    o.updateWorldMatrix(true,false);for(let i=0;i<pos.count;i++)bounds.expandByPoint(v.fromBufferAttribute(pos,i).applyMatrix4(o.matrixWorld));
  });
  const size=bounds.getSize(new T.Vector3());bounds.getCenter(focus);
  const pivot=new T.Group();
  const neck=new T.Vector3(focus.x,bounds.min.y+size.y*.21,focus.z);
  pivot.position.copy(neck);
  scene.add(pivot);
  pivot.attach(model);
  const eyeTurn=new T.Quaternion();
  const eyeAngle=new T.Euler(0,0,0,'YXZ');
  // Crop below the jaw so the neck continues naturally past the edge of the mounted screen.
  width=size.x;height=size.y*.82;focus.y+=size.y*.087;
  camera.position.copy(focus).add(new T.Vector3(0,.008,2.5));camera.lookAt(focus);
  key.target.position.copy(focus);key.position.copy(focus).add(new T.Vector3(-1.5,1.52,2.01));
  resize();
  function render(data=null, seconds=0, attention=null){
    if(data){
      const f=Math.max(0,seconds*data.fps);
      const i=Math.min(Math.floor(f),data.weights.length-1),j=Math.min(i+1,data.weights.length-1);
      const a=data.weights[i],b=data.weights[j],u=Math.min(1,f-i);
      for(const m of meshes)for(let k=0;k<a.length;k++)m.morphTargetInfluences[k]=a[k]+(b[k]-a[k])*u;
    }
    if(attention){
      pivot.rotation.set(attention.pitch,attention.yaw,attention.roll,'YXZ');
      pivot.position.y=neck.y+attention.rise;
      eyeAngle.set(attention.eyePitch,attention.eyeYaw,0);
      eyeTurn.setFromEuler(eyeAngle);
      for(const eye of eyes)eye.mesh.quaternion.copy(eye.neutral).multiply(eyeTurn);
      for(const {mesh,index} of eyelids)mesh.morphTargetInfluences[index]=attention.blink??0;
    }
    renderer.render(scene,camera);
  }
  return {render,neutral};
}
