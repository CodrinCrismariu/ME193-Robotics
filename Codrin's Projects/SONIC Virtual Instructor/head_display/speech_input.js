// Collect a single speech turn. The host re-arms the microphone after the reply.
class SpeechInput extends AudioWorkletProcessor {
  constructor() {
    super();
    this.blockLength = Math.round(sampleRate * .02);
    this.block = new Float32Array(this.blockLength);
    this.filled = 0;
    this.floor = .0025;
    this.enabled = false;
    this.port.onmessage = ({data}) => {
      this.enabled = data === 'listen' || data === 'listen-early';
      this.previewQuiet = data === 'listen-early' ? 10 : 17;
      this.reset();
    };
    this.reset();
  }
  reset() {
    this.pre = [];
    this.frames = [];
    this.filled = 0;
    this.voiced = 0;
    this.quiet = 0;
    this.previewSize = 0;
  }

  packet(keep) {
    const pcm = new Float32Array(keep*this.blockLength);
    for (let i=0; i<keep; i++) pcm.set(this.frames[i],i*this.blockLength);
    return pcm;
  }
  accept(frame) {
    let energy = 0;
    for (const v of frame) energy += v*v;
    const rms = Math.sqrt(energy/frame.length);
    const threshold = Math.min(.06, Math.max(.006, 3*this.floor));
    const speaking = rms > threshold;
    if (!this.frames.length) {
      this.pre.push(frame);
      if (this.pre.length > 14) this.pre.shift();
      if (!speaking) this.floor = .985*this.floor + .015*rms;
      this.voiced = speaking ? this.voiced+1 : 0;
      if (this.voiced >= 3) {
        this.frames = this.pre;
        this.pre = [];
        this.port.postMessage({type:'onset'});
      }
      return;
    }
    this.frames.push(frame);
    if (speaking && this.previewSize) {
      this.previewSize=0;
      this.port.postMessage({type:'resumed'});
    }
    this.voiced += speaking ? 1 : 0;
    this.quiet = speaking ? 0 : this.quiet+1;
    // Decode a tentative endpoint during the silence before we commit the turn.
    // A later word invalidates the preview without sending an early command.
    if (this.quiet===this.previewQuiet && this.voiced>=7 && !this.previewSize) {
      this.previewSize=this.frames.length-this.quiet+9;
      const preview=this.packet(this.previewSize);
      this.port.postMessage({type:'preview',pcm:preview,rate:sampleRate},[preview.buffer]);
    }
    // Keep deliberate pauses between a question and its qualifier in one turn.
    if (this.quiet < 60 && this.frames.length < 745) return;
    if (this.voiced < 7) {
      this.reset();
      this.port.postMessage({type:'quiet'});
      return;
    }
    const keep = this.frames.length - Math.max(0, this.quiet-9);
    const reuse=keep===this.previewSize;
    const pcm=this.packet(keep);
    const quietMs=this.quiet*this.blockLength*1000/sampleRate;
    this.enabled = false;
    this.reset();
    this.port.postMessage({type:'utterance',pcm,reuse,quietMs,rate:sampleRate},[pcm.buffer]);
  }
  process(inputs) {
    const source = inputs[0]?.[0];
    if (!this.enabled || !source) return true;
    for (let i=0; i<source.length && this.enabled; ) {
      const count = Math.min(this.blockLength-this.filled, source.length-i);
      this.block.set(source.subarray(i,i+count),this.filled);
      i += count;
      this.filled += count;
      if (this.filled === this.blockLength) {
        const frame = this.block;
        this.block = new Float32Array(this.blockLength);
        this.filled = 0;
        this.accept(frame);
      }
    }
    return true;
  }
}
registerProcessor('instructor-speech-input', SpeechInput);
