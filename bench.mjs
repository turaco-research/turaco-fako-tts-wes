import init, {Model} from 'phonon-tts/raw'
import {readFileSync as read, writeFileSync as write} from 'node:fs'
import {cpus} from 'node:os'
const [weights,tokenizer,config,voice,script,out] = process.argv.slice(2)
const started=performance.now()
await init({module_or_path:read(new URL(import.meta.resolve('phonon-tts/wasm/phonon_tts_simd_bg.wasm')))})
const model=await Model.load(read(weights),read(tokenizer),read(config),'q8','none','none',undefined,'cpu')
const speaker=model.add_voice(read(voice))
const load_ms=performance.now()-started
let peak=process.memoryUsage.rss()
const rate=model.sample_rate()
if (rate!==24000) throw Error('unexpected sample rate')
const prompts=JSON.parse(read(script))
const results=[]
for (const [i,text] of [prompts[0],...prompts].entries()){
  const start=performance.now()
  model.start_generation(speaker,text,0.7,BigInt(3407+i))
  let first, samples=0
  const frames=[]
  while(model.next_chunk()!==undefined){
    for(;;){
      const f=await model.generation_step()
      if(!f) break
      first??=performance.now()-start
      peak=Math.max(peak,process.memoryUsage.rss())
      if(!f.every(Number.isFinite)) throw Error('nonfinite output')
      frames.push(Buffer.from(new Uint8Array(f.buffer,f.byteOffset,f.byteLength)))
      samples+=f.length
      if(samples>30*rate) throw Error('generation timeout')
    }
  }
  const elapsed=performance.now()-start
  if(!samples) throw Error('empty output')
  if(i){
    write(out+'/'+(i-1)+'.f32',Buffer.concat(frames))
    results.push({first_ms:first,rtf:elapsed*rate/1000/samples,seconds:samples/rate})
  }
}
write(out+'/timing.json',JSON.stringify({cpu:cpus()[0].model,node:process.version,load_ms,peak_rss_mib:peak/1048576,results}))
