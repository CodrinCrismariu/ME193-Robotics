"""Train Vincent's acoustic-to-mouth readout from measured video with a time-blocked split."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from character.clay_portrait.bind_acoustics import AcousticTake
from character.human_base.mouth_profile import PROFILE, jaw_envelope, sample_channels, speech_features

NAMES = ['opening','width','centre_below_corners','forward','chin_below_nose',
         'left_half_opening','right_half_opening']


def ridge(x, y, widths, penalty):
    centre, target = x.mean(0), y.mean(0)
    groups = np.split(x, np.cumsum(widths)[:-1], axis=1)
    scales = []
    for group in groups:
        deviation = group.std(0)
        floor = max(np.median(deviation)*.18, .0001)
        scales.append(np.maximum(deviation, floor) * np.sqrt(group.shape[1]))
    scale = np.concatenate(scales)
    u = (x-centre)/scale
    beta = u.T @ np.linalg.solve(u @ u.T + penalty*np.eye(len(u)), y-target)
    return centre, beta/scale[:,None], target


def choose_fit(times, train, features, raw, shape, widths):
    candidates = []
    for penalty in (.15, .6, 2.4, 9.6, 38.4):
        for smoothing in (.6, 1.05, 1.6):
            errors = []
            for validation in np.array_split(np.flatnonzero(train),4):
                block = train & ((times < times[validation[0]]-.20) | (times > times[validation[-1]]+.20))
                x0, weights, y0 = ridge(features[block], shape[block], widths, penalty)
                prediction = gaussian_filter1d((raw-x0) @ weights+y0, smoothing, axis=0, mode='nearest')
                residual = sample_channels(prediction,times[validation])-shape[validation]
                errors.append(np.abs(residual).mean(0)/np.maximum(shape[block].std(0),1e-8))
            error = np.mean(errors,axis=0)
            score = np.average(error,weights=[2,1,.6,.4,1,.25,.25])
            candidates.append(dict(reg=penalty,smoothing=smoothing,score=float(score),errors=error.tolist()))
    return min(candidates,key=lambda c:c['score']), candidates


def calibration(shape, train, times, sound, optical, fit_until):
    eligible = np.flatnonzero(train & optical['fit_eligible'])
    if len(eligible) < 12:
        raise ValueError("Too few open-mouth frames for optical calibration.")
    groups = np.array_split(eligible[np.argsort(shape[eligible,0])],4)
    extent = np.column_stack((optical['upper'],optical['lower']))
    dental_open = np.array([0., *[np.median(shape[group,0]) for group in groups]])
    dental_rims = np.array([[0.,0.], *[np.clip(extent[group],0,np.quantile(extent[group],.94,axis=0)).mean(0)
                                           for group in groups]])
    opening = shape[train,0]
    gap = opening * (1-sum(np.interp(opening,dental_open,frac) for frac in dental_rims.T))
    def chin_agreement(seconds):
        return np.corrcoef(jaw_envelope(gap,times[train],seconds),shape[train,4])[0,1]
    jaw_sigma = max((0., .025, .05, .075, .10),key=chin_agreement)
    quiet = train & (shape[:,0] <= np.quantile(shape[train,0],.16))
    rest = np.median(shape[quiet],axis=0)
    phases = np.linspace(0,1,7)
    pauses = []
    for event in sound.events:
        lo,hi = event['start'],event['end']
        if event['phone']=='SIL' and hi-lo>=.18 and 0<lo<hi<=fit_until:
            pauses.append(np.column_stack([np.interp(lo+phases*(hi-lo),times[train],x) for x in shape[train].T]))
    pause_shape = np.median(pauses,axis=0) if pauses else np.tile(rest,(len(phases),1))
    return dict(dental_open=dental_open, dental_rims=dental_rims, jaw_sigma=jaw_sigma, rest=rest,
                pause_shape=pause_shape), len(pauses)


def train_profile(take, measurements, output, fit_until, validation_start):
    with np.load(measurements/'recorded-lips.npz') as measured, np.load(measurements/'dental-display.npz') as optical:
        times, geometry, fps = measured['time'], measured['geometry'], float(measured['fps'])
        if not np.array_equal(times,optical['time']):
            raise ValueError("Measurement files use different video frames.")
        train = times < fit_until
        if train.sum() < 45 or validation_start <= fit_until or validation_start >= times[-1]:
            raise ValueError("Use a training interval followed by a separate evaluation excerpt.")
        size = np.median(geometry[train,1])
        shape = geometry[:,[0,1,2,5,8,9,10]]/size
        shape[:,3] *= -1
        sound = AcousticTake(take/'voice.wav')
        raw,widths = speech_features(sound)
        features = sample_channels(raw,times)
        best, candidates = choose_fit(times,train,features,raw,shape,widths)
        x0,weights,y0 = ridge(features[train],shape[train],widths,best['reg'])
        params, pause_count = calibration(shape,train,times,sound,optical,fit_until)
        eligible = int((train & optical['fit_eligible']).sum())
    low,high = np.percentile(shape[train],[.5,99.5],axis=0)
    low[[0,5,6]] = 0
    reference = json.loads((take/'voice.json').read_text(encoding='utf8'))['reference_sha256']
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output, x_center=x0.astype('f'),readout=weights.astype('f'),y_center=y0.astype('f'),
                        smoothing=best['smoothing'],low=low,high=high,reference_sha256=reference,dimensions=NAMES,
                        source_rest_width=size,training_end_s=fit_until,validation_start_s=validation_start,**params)
    report = dict(fit_frames=int(train.sum()),fps=fps,fit_seconds=fit_until,
                  held_out=[validation_start,float(times[-1]+1/fps)],chosen=best,candidates=candidates,
                  coefficients=weights.size+y0.size,reference_sha256=reference,dental_fit_frames=eligible,pause_examples=pause_count)
    output.with_suffix('.fit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(f"Fitted {report['coefficients']} coefficients to {report['fit_frames']} frames.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("take", type=Path, help="Aligned reference audio, voice.json and transcript")
    cli.add_argument("measurements", type=Path)
    cli.add_argument("--output", type=Path, default=PROFILE)
    cli.add_argument("--fit-until", type=float, default=9.2)
    cli.add_argument("--validation-start", type=float, default=9.48)
    args = cli.parse_args()
    with threadpool_limits(2):
        train_profile(args.take,args.measurements,args.output,args.fit_until,args.validation_start)

