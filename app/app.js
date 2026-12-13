const input=document.getElementById('imageInput');
const zone=document.getElementById('dropzone');
const preview=document.getElementById('preview');
const empty=document.getElementById('emptyState');
const fileName=document.getElementById('fileName');
const button=document.getElementById('predictButton');
const placeholder=document.getElementById('resultPlaceholder');
const result=document.getElementById('result');
const error=document.getElementById('error');
let chosen=null;
let previewUrl=null;
const percent=value=>`${(value*100).toLocaleString('vi-VN',{maximumFractionDigits:1})}%`;
function selectFile(file){
  if(!file)return;
  if(!file.type.startsWith('image/')){showError('Vui lòng chọn tệp ảnh.');return}
  if(file.size>10*1024*1024){showError('Ảnh phải nhỏ hơn 10 MB.');return}
  if(previewUrl)URL.revokeObjectURL(previewUrl);
  chosen=file;previewUrl=URL.createObjectURL(file);preview.src=previewUrl;preview.hidden=false;empty.hidden=true;
  fileName.textContent=file.name;button.disabled=false;placeholder.hidden=false;result.hidden=true;error.hidden=true;
}
function showError(message){error.textContent=message;error.hidden=false}
input.addEventListener('change',()=>selectFile(input.files[0]));
for(const event of ['dragenter','dragover'])zone.addEventListener(event,e=>{e.preventDefault();zone.classList.add('dragover')});
for(const event of ['dragleave','drop'])zone.addEventListener(event,e=>{e.preventDefault();zone.classList.remove('dragover')});
zone.addEventListener('drop',e=>selectFile(e.dataTransfer.files[0]));
button.addEventListener('click',async()=>{
  if(!chosen)return;
  button.disabled=true;button.textContent='Đang phân loại…';error.hidden=true;
  try{
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':chosen.type},body:chosen});
    const data=await response.json();
    if(!response.ok)throw new Error(data.error||'Không thể phân loại ảnh.');
    const [top,...others]=data.predictions;
    document.getElementById('topLabel').textContent=top.label_vi;
    document.getElementById('topScore').textContent=percent(top.probability);
    document.getElementById('topBar').style.width=percent(top.probability);
    const list=document.getElementById('otherResults');list.replaceChildren();
    for(const item of others.slice(0,3)){
      const row=document.createElement('div');row.className='other-row';
      const name=document.createElement('span');name.textContent=item.label_vi;
      const score=document.createElement('b');score.textContent=percent(item.probability);
      row.append(name,score);list.append(row);
    }
    placeholder.hidden=true;result.hidden=false;
  }catch(e){showError(e.message)}finally{button.disabled=false;button.textContent='Phân loại ảnh'}
});
fetch('/api/model').then(r=>r.json()).then(data=>{
  document.getElementById('modelInfo').textContent=`MobileNetV2 · ${data.classes.length} lớp RealWaste · validation macro F1 ${percent(data.validation_macro_f1)}`;
}).catch(()=>{});
