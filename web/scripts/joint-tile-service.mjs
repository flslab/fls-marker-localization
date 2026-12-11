import { planJointTiles } from './joint-tile-planner.mjs';

export function jointTileService() {
  let busy = false;
  const middleware = (req, res, next) => {
    if (req.url !== '/api/joint-tiles') return next();
    const host = req.headers.host || '';
    const origin = req.headers.origin;
    const send = (status, value) => { res.writeHead(status, {'Content-Type':'application/json'}); res.end(JSON.stringify(value)); };
    if (!/^(localhost|127\.0\.0\.1)(:\d+)?$/.test(host) || (origin && origin !== `http://${host}`)) return send(403,{error:'Joint solving is restricted to this local web preview.'});
    if (req.method !== 'POST' || !req.headers['content-type']?.startsWith('application/json')) return send(405,{error:'POST JSON required.'});
    if(busy) return send(409,{error:'A joint solve is already running.'});
    let body='';
    req.on('data', chunk => {body+=chunk;if(body.length>2000000)req.destroy();});
    req.on('end', async()=>{busy=true;try{send(200,await planJointTiles(JSON.parse(body)));}catch(e){send(422,{error:e.message});}finally{busy=false;}});
  };
  return {name:'joint-tile-gurobi',configureServer(server){server.middlewares.use(middleware);},configurePreviewServer(server){server.middlewares.use(middleware);}};
}
