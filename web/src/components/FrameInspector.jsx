import { AlertTriangle, CheckCircle2, CircleDot, Layers3, ScanLine } from 'lucide-react';
import { AutoDataTable, KeyValueView } from './DataViews.jsx';
import { formatNumber, formatRawTime, valueToText } from '../lib/logModel.js';

function Vector({ value, labels = ['X', 'Y', 'Z'] }) {
  return (
    <div className="vector">
      {labels.map((label, index) => <div key={label}><span>{label}</span><b>{formatNumber(value?.[index], 6)}</b></div>)}
    </div>
  );
}

function Detail({ title, count, children, open = false }) {
  return (
    <details className="inspector-detail" open={open}>
      <summary><span>{title}</span>{count !== undefined && <b>{count}</b>}</summary>
      <div className="detail-content">{children}</div>
    </details>
  );
}

const TECHNIQUE_LABELS = { shared_attitude: 'SA', pnp: 'PnP' };

function limitText(value) {
  if (value === 'all') return 'all';
  return value === null || value === undefined ? '—' : `≤ ${value}`;
}

function PoseCard({ pose, index }) {
  const raw = pose.raw || {};
  const corrected = pose.correctionApplied === true;
  const tags = pose.kind === 'camera-world' ? [
    pose.markersUsed !== null && pose.markersUsed !== undefined ? `${pose.markersUsed} markers` : null,
    pose.solver,
    pose.correctionApplied === null || pose.correctionApplied === undefined ? null : (corrected ? 'corrected' : 'uncorrected'),
  ].filter(Boolean) : [];
  return (
    <article className="pose-card">
      <div className="pose-title"><CircleDot size={15} /><strong>{pose.label}</strong><span>{pose.source}</span></div>
      {tags.length > 0 && <div className="pose-tags">{tags.map((tag) => <span key={tag} className={tag === 'corrected' ? 'pose-tag corrected' : 'pose-tag'}>{tag}</span>)}</div>}
      {pose.position && <><h4>Position <em>m · {pose.frameLabel}</em></h4><Vector value={pose.position} /></>}
      {pose.filteredPosition && <><h4>Filtered position <em>m</em></h4><Vector value={pose.filteredPosition} /></>}
      {pose.orientation && <><h4>Orientation <em>rad · roll/pitch/yaw</em></h4><Vector value={pose.orientation} labels={['R', 'P', 'Y']} /></>}
      {pose.kind === 'camera-world' && pose.dronePosition && <><h4>{corrected ? 'Published drone position' : 'Drone position'} <em>m · {corrected ? 'corrected world frame' : 'world frame'}</em></h4><Vector value={pose.dronePosition} /></>}
      {pose.kind === 'camera-world' && pose.droneOrientation && <><h4>{corrected ? 'Published drone orientation' : 'Drone orientation'} <em>rad · {corrected ? 'corrected world frame' : 'world frame'} · roll/pitch/yaw</em></h4><Vector value={pose.droneOrientation} labels={['R', 'P', 'Y']} /></>}
      {corrected && pose.gridDronePosition && <><h4>Drone before world correction <em>m · grid frame</em></h4><Vector value={pose.gridDronePosition} /></>}
      {pose.kind === 'camera-world' && pose.markerPosition && <><h4>Marker position <em>m · camera frame</em></h4><Vector value={pose.markerPosition} /></>}
      {pose.kind === 'camera-world' && pose.markerOrientation && <><h4>Marker orientation <em>rad · camera frame · roll/pitch/yaw</em></h4><Vector value={pose.markerOrientation} labels={['R', 'P', 'Y']} /></>}
      {pose.kind === 'legacy' && pose.entity === 'marker' && pose.cameraPosition && <><h4>Camera in marker frame <em>m</em></h4><Vector value={pose.cameraPosition} /></>}
      {pose.kind === 'legacy' && pose.entity === 'camera' && pose.markerPosition && <><h4>Marker in camera frame <em>m</em></h4><Vector value={pose.markerPosition} /></>}
      <Detail title={`Complete pose ${index + 1} JSON`}><pre className="mini-json">{JSON.stringify(raw, null, 2)}</pre></Detail>
    </article>
  );
}

export default function FrameInspector({ model, frameIndex }) {
  const frame = model.frames[frameIndex];
  if (!frame) return <aside className="panel inspector full-inspector"><div className="empty-state"><strong>No frame selected</strong></div></aside>;
  const grid = frame.grid;
  const localizer = model.localizer;
  const perTechnique = localizer?.markerSelection === 'per-technique';
  const gridCounters = grid ? [
    ['Tracked', grid.tracked_decoded_marker_count], ['Eligible', grid.decoded_marker_count],
    [perTechnique ? 'Associated' : 'Accepted', grid.accepted_marker_count], ['Required', grid.required_marker_count],
    ...(perTechnique || frame.counts.sharedAttitudeMarkers !== null || frame.counts.pnpMarkers !== null
      ? [['SA markers', frame.counts.sharedAttitudeMarkers], ['PnP markers', frame.counts.pnpMarkers]]
      : []),
    ['Windows', grid.complete_window_count], ['Candidates', grid.candidate_count],
    ['Best match', grid.best_match_count], ['Max age', `${formatNumber(grid.max_marker_age, 4)} s`],
  ] : [];
  return (
    <aside className="panel inspector full-inspector">
      <div className="panel-head inspector-head">
        <div><span className="eyebrow">CURRENT SAMPLE</span><h2>Frame {frame.frameId}</h2></div>
        <span className={frame.poseValid ? 'success-pill' : 'failure-pill'}>{frame.poseValid ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}{frame.poseValid ? 'POSE VALID' : 'NO VALID POSE'}</span>
      </div>
      <div className="inspect-time">
        <div><span>Normalized time</span><strong>{formatNumber(frame.t, 6)} <small>s</small></strong></div>
        <div><span>Raw time</span><b title={formatRawTime(frame.rawTime)}>{formatRawTime(frame.rawTime)}</b></div>
      </div>
      <div className="inspector-scroll">
        {frame.poses.length ? frame.poses.map((pose, index) => <PoseCard key={index} pose={pose} index={index} />) : (
          <div className="no-pose-card"><ScanLine size={18} /><div><strong>No pose record</strong><span>Detection and lookup diagnostics may still be available below.</span></div></div>
        )}
        <section className="quality summary-quality">
          <div><span>Reprojection error</span><b>{formatNumber(frame.reprojectionError, 4)} <small>px</small></b></div>
          <div><span>Pose records</span><b>{frame.poseRecords.length}</b></div>
          <div><span>Blobs</span><b>{frame.blobs.length}</b></div>
        </section>

        {grid && <Detail title="Localization diagnostics" open>
          <div className="diagnostic-status"><span className={`status-dot status-${grid.status}`} /> <div><strong>{grid.status || 'unknown'}</strong><p>{grid.message || 'No diagnostic message.'}</p></div></div>
          <div className="lookup-row"><span>grid</span><b>{frame.gridType || 'unknown'}{frame.tile ? ` · tile ${frame.tile.i},${frame.tile.j}` : ''}</b><span>lookup</span><b>{grid.lookup_status || 'unknown'}</b></div>
          {localizer && <div className="lookup-row localizer-row">
            <span>selection</span><b title={perTechnique ? 'Shared attitude and PnP choose their own marker subsets' : 'One marker subset (maximum_pose_points) feeds both techniques'}>{perTechnique ? 'per technique' : 'shared'} · SA {limitText(localizer.pointLimits.shared_attitude)} · PnP {limitText(localizer.pointLimits.pnp)}</b>
            <span>correction</span><b title={localizer.poseCorrection.file || undefined}>{!localizer.poseCorrection.supported ? 'not logged' : (localizer.poseCorrection.applied ? 'applied' : 'off')}</b>
          </div>}
          <div className="counter-grid">{gridCounters.map(([label, value]) => <div key={label}><span>{label}</span><b>{valueToText(value)}</b></div>)}</div>
          {grid.window_match && <><h4>Window match</h4><KeyValueView data={grid.window_match} /></>}
          {(grid.reprojection_rms_px ?? grid.reprojection_error) !== undefined && <div className="diagnostic-foot"><span>Grid RMS reprojection error</span><b>{valueToText(grid.reprojection_rms_px ?? grid.reprojection_error)} px</b></div>}
        </Detail>}

        <Detail title="Blob detections" count={frame.blobs.length}>
          <AutoDataTable rows={frame.blobs} />
        </Detail>
        {grid && <>
          <Detail title="Decoded tracks" count={grid.decoded_tracks?.length || 0}>
            <AutoDataTable rows={grid.decoded_tracks || []} />
          </Detail>
          <Detail title="Relative markers" count={grid.relative_markers?.length || 0}>
            <AutoDataTable rows={grid.relative_markers || []} />
          </Detail>
          <Detail title="Matched markers" count={grid.matched_markers?.length || 0}>
            <AutoDataTable rows={(grid.matched_markers || []).map((marker, index) => (frame.markerUsage?.[index] && !perTechnique
              ? { ...marker, used_by: Object.entries(frame.markerUsage[index]).filter(([, used]) => used).map(([technique]) => TECHNIQUE_LABELS[technique]).join('+') || (Object.values(frame.markerUsage[index]).every((used) => used === null) ? '—' : 'none') }
              : marker))} />
          </Detail>
        </>}
        <Detail title="Complete frame JSON">
          <pre className="mini-json">{JSON.stringify(frame.safeRaw, null, 2)}</pre>
        </Detail>
        <div className="coverage-note"><Layers3 size={14} /> Every field in this frame is preserved in the complete JSON view.</div>
      </div>
    </aside>
  );
}
