(() => {
  'use strict';
  // Saved numeric values only: no forecasting, inference or invented missing data.
  const svgNS = 'http://www.w3.org/2000/svg';
  const element = (name, className, text) => {
    const node = document.createElement(name); if (className) node.className = className;
    if (text !== undefined) node.textContent = text; return node;
  };
  const svgNode = (name, attrs, text) => {
    const node = document.createElementNS(svgNS, name);
    Object.entries(attrs || {}).forEach(([key, value]) => node.setAttribute(key, String(value)));
    if (text !== undefined) node.textContent = text; return node;
  };
  const numeric = cell => cell?.dataset.number === 'true' && Number.isFinite(Number(cell.dataset.order));
  const compact = value => new Intl.NumberFormat(undefined, {maximumSignificantDigits:4}).format(value);
  const visualization = (section, rows) => {
    const headers = Array.from(section.querySelectorAll('th'));
    const columns = headers.map((header, i) => ({index:i, key:header.dataset.key,
      label:header.textContent.replace('↕','').trim()})).filter(col => rows.some(row => numeric(row.cells[col.index])));
    if (!columns.length || rows.length < 2) return {update:() => {}};
    const labels = headers.findIndex((h, i) => ['title','name','candidate','label'].includes(h.dataset.key));
    const labelIndex = labels >= 0 ? labels : headers.findIndex((h, i) => !columns.some(c => c.index === i));
    const panel = element('section', 'insight-chart'); panel.setAttribute('aria-label', 'Explore saved numeric values');
    const toolbar = element('div', 'chart-toolbar');
    toolbar.append(element('strong', '', 'Explore saved values'));
    const select = (label, choices) => {
      const wrapper = element('label', '', label), input = element('select');
      choices.forEach(choice => {const option = element('option','',choice.label); option.value = choice.value; input.append(option);});
      wrapper.append(input); toolbar.append(wrapper); return input;
    };
    const mode = select('View', [{value:'bars',label:'Compare'}, ...(columns.length > 1 ? [{value:'map',label:'Relationship'}] : [])]);
    const primary = select('Measure', columns.map(c => ({value:c.index,label:c.label})));
    const secondary = select('Against', columns.map(c => ({value:c.index,label:c.label})));
    const preferred = columns.find(c => !['rank','id'].includes(c.key)) || columns[0]; primary.value = preferred.index;
    secondary.value = (columns.find(c => c.index !== preferred.index) || columns[0]).index;
    const viewport = element('div', 'chart-viewport');
    const picture = svgNode('svg', {viewBox:'0 0 900 350',role:'img','aria-label':'Saved values comparison'}); viewport.append(picture);
    const caption = element('p','chart-caption'), detail = element('p','chart-detail','Select a mark to inspect its saved values.');
    detail.setAttribute('aria-live','polite'); panel.append(toolbar,viewport,caption,detail);
    section.querySelector('.table-heading').after(panel);
    let selected = rows;
    const render = () => {
      picture.replaceChildren(); const a = columns.find(c => String(c.index) === primary.value);
      const b = columns.find(c => String(c.index) === secondary.value); const scatter = mode.value === 'map';
      secondary.closest('label').hidden = !scatter;
      const valid = selected.filter(row => numeric(row.cells[a.index]) && (!scatter || numeric(row.cells[b.index])));
      const displayed = valid.slice(0, scatter ? 200 : 20);
      caption.textContent = `${displayed.length} of ${valid.length} matching records with saved numeric values${displayed.length < valid.length ? ' · first records in the table order' : ''}. Missing values are omitted. Charts are not verification.`;
      if (!displayed.length) {picture.append(svgNode('text',{x:32,y:70,class:'chart-label'},'No numeric values in the filtered records.')); return;}
      const labelFor = (row, i) => labelIndex >= 0 ? row.cells[labelIndex].textContent.trim() : `Record ${i+1}`;
      const domain = values => {let low=Math.min(0,...values),high=Math.max(0,...values);if(low===high)high=low+1;return [low,high];};
      const values = displayed.map(row=>Number(row.cells[a.index].dataset.order));
      const lowColumn=columns.find(c=>c.key===a.key+'_low'),highColumn=columns.find(c=>c.key===a.key+'_high');
      const intervals=displayed.map((row,i)=>{if(!lowColumn||!highColumn||!numeric(row.cells[lowColumn.index])||!numeric(row.cells[highColumn.index]))return null;const lo=Number(row.cells[lowColumn.index].dataset.order),hi=Number(row.cells[highColumn.index].dataset.order);return lo<=values[i]&&values[i]<=hi?[lo,hi]:null;});
      if(!scatter&&intervals.some(Boolean))caption.textContent+=' Lines show the saved low–high ranges.';
      const [low,high] = domain(scatter?values:[...values,...intervals.filter(Boolean).flat()]); const left=220,right=850,top=30,bottom=290;
      const x = value => left+(value-low)/(high-low)*(right-left);
      const explain = (node,row,i) => {
        const summary = labelFor(row,i)+' · '+columns.filter(c=>numeric(row.cells[c.index])).map(c=>c.label+': '+row.cells[c.index].textContent.trim()).join(' · ');
        node.append(svgNode('title',{},summary)); node.setAttribute('tabindex','0'); node.setAttribute('role','button'); node.setAttribute('aria-label',summary);
        const show = () => {detail.textContent=summary; picture.querySelectorAll('[data-selected]').forEach(n=>n.removeAttribute('data-selected'));node.setAttribute('data-selected','true');};
        node.addEventListener('click',show);node.addEventListener('focus',show);
        node.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();show();}});
      };
      for(let tick=0;tick<=4;tick++){
        const value=low+(high-low)*tick/4,location=x(value);
        picture.append(svgNode('line',{x1:location,x2:location,y1:top,y2:bottom,class:'chart-grid'}));
        picture.append(svgNode('text',{x:location,y:bottom+24,'text-anchor':'middle',class:'chart-label'},compact(value)));
      }
      picture.append(svgNode('text',{x:(left+right)/2,y:bottom+52,'text-anchor':'middle',class:'chart-label'},a.label));
      if(scatter){
        const yValues=displayed.map(row=>Number(row.cells[b.index].dataset.order));const[yLow,yHigh]=domain(yValues);
        const y=value=>bottom-(value-yLow)/(yHigh-yLow)*(bottom-top);
        for(let tick=0;tick<=4;tick++){const value=yLow+(yHigh-yLow)*tick/4,location=y(value);
          picture.append(svgNode('line',{x1:left,x2:right,y1:location,y2:location,class:'chart-grid'}));
          picture.append(svgNode('text',{x:left-12,y:location+4,'text-anchor':'end',class:'chart-label'},compact(value)));}
        picture.append(svgNode('text',{transform:'translate(45 160) rotate(-90)','text-anchor':'middle',class:'chart-label'},b.label));
        displayed.forEach((row,i)=>{const mark=svgNode('circle',{cx:x(values[i]),cy:y(yValues[i]),r:6,class:'chart-dot'});explain(mark,row,i);picture.append(mark);});
      }else{
        const step=(bottom-top)/displayed.length;
        displayed.forEach((row,i)=>{const value=values[i],zero=x(0),location=x(value),cy=top+step*(i+.5);
          const group=svgNode('g',{class:'chart-mark'});const label=labelFor(row,i);
          group.append(svgNode('text',{x:left-12,y:cy+4,'text-anchor':'end',class:'chart-label'},label.length>30?label.slice(0,29)+'…':label));
          group.append(svgNode('rect',{x:Math.min(zero,location),y:cy-step*.29,width:Math.max(.8,Math.abs(location-zero)),height:step*.58,rx:2,class:value<0?'chart-bar negative':'chart-bar'}));
          if(intervals[i]){const[lo,hi]=intervals[i];group.append(svgNode('line',{x1:x(lo),x2:x(hi),y1:cy,y2:cy,class:'chart-range'}));[lo,hi].forEach(v=>group.append(svgNode('line',{x1:x(v),x2:x(v),y1:cy-step*.32,y2:cy+step*.32,class:'chart-range'})));}
          explain(group,row,i);picture.append(group);
        });
      }
    };
    [mode,primary,secondary].forEach(control=>control.addEventListener('change',render));
    return {update:records=>{selected=records;render();}};
  };

  document.querySelectorAll('[data-table]').forEach(section => {
    const tbody = section.querySelector('tbody');
    const rows = Array.from(tbody.rows);
    const filter = section.querySelector('input[type="search"]');
    const counter = section.querySelector('[data-table-count]');
    const previous = section.querySelector('[data-prev]');
    const next = section.querySelector('[data-next]');
    const pageSize = 25;
    const chart = visualization(section, rows);
    let page = 0, column = -1, ascending = true;
    const draw = () => {
      const query = filter.value.trim().toLocaleLowerCase();
      let selected = rows.filter(row => row.textContent.toLocaleLowerCase().includes(query));
      if (column >= 0) selected.sort((a, b) => {
        const x = a.cells[column], y = b.cells[column];
        const numeric = x.dataset.number === 'true' && y.dataset.number === 'true';
        const cmp = numeric ? Number(x.dataset.order) - Number(y.dataset.order) : x.dataset.order.localeCompare(y.dataset.order, undefined, {numeric:true});
        return ascending ? cmp : -cmp;
      });
      page = Math.max(0, Math.min(page, Math.ceil(selected.length / pageSize) - 1));
      const visible = selected.slice(page * pageSize, (page + 1) * pageSize);
      rows.forEach(row => {row.hidden = true;});
      selected.forEach(row => tbody.append(row));
      visible.forEach(row => {row.hidden = false;});
      const start = selected.length ? page * pageSize + 1 : 0;
      counter.textContent = `${start}–${Math.min((page + 1) * pageSize, selected.length)} of ${selected.length} matching rows · ${rows.length} saved`;
      chart.update(selected);
      previous.disabled = page === 0;
      next.disabled = (page + 1) * pageSize >= selected.length;
    };
    filter.addEventListener('input', () => {page = 0; draw();});
    previous.addEventListener('click', () => {page--; draw();});
    next.addEventListener('click', () => {page++; draw();});
    section.querySelectorAll('[data-column]').forEach(button => button.addEventListener('click', () => {
      const selectedColumn = Number(button.dataset.column);
      ascending = column === selectedColumn ? !ascending : true;
      column = selectedColumn; page = 0;
      section.querySelectorAll('th').forEach(th => th.removeAttribute('aria-sort'));
      button.closest('th').setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
      draw();
    }));
    draw();
  });
  let touched = Date.now();
  ['pointerdown','keydown','input','wheel','touchstart'].forEach(name => document.addEventListener(name, () => {touched = Date.now();}, {passive:true}));
  document.getElementById('refresh')?.addEventListener('click', () => location.reload());
  const automatic = document.getElementById('auto-refresh');
  try {automatic.checked = sessionStorage.getItem('pandora-site-auto-refresh') !== 'off';} catch (_) {}
  automatic.addEventListener('change', () => {try {sessionStorage.setItem('pandora-site-auto-refresh', automatic.checked ? 'on' : 'off');} catch (_) {}});
  setInterval(() => {
    if (!automatic.checked || document.hidden || Date.now() - touched < 60000) return;
    if (Array.from(document.querySelectorAll('video,audio')).some(media => !media.paused)) return;
    if (document.activeElement?.matches('input,textarea,select,iframe')) return;
    location.reload();
  }, 60000);
})();
