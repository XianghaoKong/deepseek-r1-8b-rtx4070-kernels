const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { DatabaseSync } = require('node:sqlite');

const data = path.join(__dirname, 'data');
const output = path.resolve(__dirname, '../../outputs/R1-Long-Context-Attention');
const base = JSON.parse(fs.readFileSync(path.join(output, 'baseline.json'), 'utf8'));
const MiB = 1024 ** 2;
const captureStep = 32;
const firstLayer = 17;
const samples = [];
const summaries = [];
const traffic = [];

const metrics = {
    ncu_ns: ['gpu__time_duration.sum', 'ns'],
    dram_read_bytes: ['dram__bytes_read.sum', 'byte'],
    dram_write_bytes: ['dram__bytes_write.sum', 'byte'],
    dram_peak_pct: ['dram__throughput.avg.pct_of_peak_sustained_elapsed', '%'],
    l2_read_hit_pct: ['lts__t_sector_op_read_hit_rate.pct', '%'],
    l2_read_sectors: ['lts__t_sectors_op_read.sum', 'sector'],
    active_warps_pct: ['sm__warps_active.avg.pct_of_peak_sustained_active', '%'],
    sm_throughput_pct: ['sm__throughput.avg.pct_of_peak_sustained_elapsed', '%'],
};

// Raw Nsight CSV uses quoted fields for template names, grid shapes and numbers.
function fields(line) {
    const result = [];
    let value = '', quoted = false;
    for (let i = 0; i < line.length; i++) {
        const c = line[i];
        if (c === '"' && quoted && line[i + 1] === '"') {
            value += '"';
            i++;
        } else if (c === '"') {
            quoted = !quoted;
        } else if (c === ',' && !quoted) {
            result.push(value);
            value = '';
        } else {
            value += c;
        }
    }
    assert.equal(quoted, false, 'unclosed CSV field');
    return [...result, value];
}
function loadNcu(length) {
    const contents = fs.readFileSync(path.join(data, 'ncu-' + length + '-raw.csv'), 'utf8');
    const [header, units, ...records] = contents.trim().replace(/^\uFEFF/, '').split(/\r?\n/).map(fields);
    for (const [name, unit] of Object.values(metrics)) {
        assert.equal(units[header.indexOf(name)], unit, name + ' unit mismatch');
    }
    assert.equal(records.length, 6);
    return records.map(values => {
        assert.equal(values.length, header.length);
        return Object.fromEntries(header.map((h, i) => [h, values[i]]));
    });
}
function loadTraceSamples(length) {
    const db = new DatabaseSync(path.join(data, 'trace-' + length + '.sqlite'), { readOnly: true });
    try {
        const rows = db.prepare(`
            select s.value as name, k.end-k.start as ns,
                   k.gridX as gx, k.gridY as gy, k.gridZ as gz,
                   k.blockX as bx, k.blockY as by, k.blockZ as bz
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName = s.id
            where k.deviceId = 0 and (s.value like '%flash_attn_ext_vec<%'
                  or s.value like '%flash_attn_combine_results<%') order by k.start
        `).all();
        assert.equal(rows.length, 64 * 36 * 2);
        const begin = ((captureStep - 1) * 36 + firstLayer) * 2;
        return rows.slice(begin, begin + 6);
    } finally {
        db.close();
    }
}
function numbers(shape) {
    return shape.match(/\d+/g).map(Number);
}
function csv(name, rows) {
    const keys = Object.keys(rows[0]);
    const quote = value => /[,"\r\n]/.test(String(value)) ? '"' + String(value).replaceAll('"', '""') + '"' : String(value);
    const lines = [keys.join(','), ...rows.map(row => keys.map(k => quote(row[k])).join(','))];
    fs.writeFileSync(path.join(output, name), lines.join('\r\n') + '\r\n');
}
function distribution(values) {
    assert.equal(values.length, 3);
    const [min, median, max] = values.toSorted((a, b) => a - b);
    return { min, median, max };
}
for (const length of base.lengths) {
    const ncu = loadNcu(length);
    const trace = loadTraceSamples(length);
    const mode = fs.readFileSync(path.join(data, 'counter-mode-' + length + '.txt'), 'utf8').trim();
    const shape = base.shapeSamples[length];
    const bytesPerRow = 2 * 8 * 128 * 2;
    const unique = shape.visibleAtCapture * bytesPerRow;
    const aligned = shape.kvTensorRows * bytesPerRow;
    const group = [];
    for (let i = 0; i < ncu.length; i++) {
        const row = ncu[i], ref = trace[i];
        const kind = i % 2 === 0 ? 'main' : 'combine';
        const functionName = kind === 'main' ? 'flash_attn_ext_vec<' : 'flash_attn_combine_results<';
        assert.equal(+row.ID, i);
        assert.ok(row['Kernel Name'].includes(functionName) && ref.name.includes(functionName));
        assert.deepEqual(numbers(row['Grid Size']), [ref.gx, ref.gy, ref.gz]);
        assert.deepEqual(numbers(row['Block Size']), [ref.bx, ref.by, ref.bz]);
        const s = {
            prefix: length, step: captureStep, layer_zero_based: firstLayer + Math.floor(i / 2),
            kernel: kind, launch_id: i, grid: row['Grid Size'], block: row['Block Size'],
            visible_kv: shape.visibleAtCapture, tensor_rows: shape.kvTensorRows,
            kv_unique_bytes: unique, kv_aligned_bytes: aligned, mode,
            nsys_us: ref.ns / 1000,
        };
        for (const [key, [name]] of Object.entries(metrics)) {
            const value = Number(row[name].replaceAll(',', ''));
            assert.ok(row[name].length && Number.isFinite(value), 'invalid ' + name);
            s[key] = value;
        }
        s.ncu_us = s.ncu_ns / 1000;
        s.dram_read_mib = s.dram_read_bytes / MiB;
        s.dram_write_mib = s.dram_write_bytes / MiB;
        s.dram_rw_gbs = (s.dram_read_bytes + s.dram_write_bytes) / s.ncu_ns;
        s.dram_read_gbs = s.dram_read_bytes / s.ncu_ns;
        s.l2_read_mib = s.l2_read_sectors * 32 / MiB;
        s.dram_read_vs_visible_kv = s.dram_read_bytes / unique;
        s.dram_read_vs_aligned_kv = s.dram_read_bytes / aligned;
        s.l2_reads_vs_visible_kv = s.l2_read_sectors * 32 / unique;
        group.push(s);
        samples.push(s);
    }
    for (const kind of ['main', 'combine']) {
        const row = { prefix: length, kernel: kind, visible_kv: shape.visibleAtCapture,
            tensor_rows: shape.kvTensorRows, kv_unique_mib: unique / MiB, kv_aligned_mib: aligned / MiB };
        const subset = group.filter(s => s.kernel === kind);
        for (const key of ['nsys_us', 'ncu_us', 'dram_read_mib', 'dram_write_mib', 'dram_rw_gbs', 'dram_read_gbs',
            'dram_peak_pct', 'l2_read_mib', 'l2_read_hit_pct', 'active_warps_pct', 'sm_throughput_pct',
            'dram_read_vs_visible_kv', 'dram_read_vs_aligned_kv', 'l2_reads_vs_visible_kv']) {
            const d = distribution(subset.map(s => s[key]));
            row[key + '_median'] = d.median;
            row[key + '_min'] = d.min;
            row[key + '_max'] = d.max;
        }
        summaries.push(row);
    }
    const main = summaries.find(s => s.prefix === length && s.kernel === 'main');
    const timing = base.speed[length], sys = base.systems[length];
    traffic.push({
        prefix: length, prefill_ms: timing.prefillMs.median, tpot_ms: timing.tokenMs.median,
        tokens_per_s: timing.tokPerSec, attention_main_36layers_ms: sys.mainUs.median / 1000,
        attention_combine_36layers_ms: sys.mergeUs.median / 1000, attention_36layers_ms: sys.attnMs.median,
        attention_gpu_time_pct: sys.gpuSharePct.median, attention_vs_unprofiled_token_pct: sys.attnToWallPct,
        main_one_layer_dram_read_mib: main.dram_read_mib_median,
        main_one_layer_dram_write_mib: main.dram_write_mib_median,
        main_one_layer_dram_rw_gbs: main.dram_rw_gbs_median,
        main_one_layer_dram_peak_pct: main.dram_peak_pct_median, main_one_layer_l2_read_hit_pct: main.l2_read_hit_pct_median,
    });
}
csv('counter-samples.csv', samples);
csv('counter-summary.csv', summaries);
csv('baseline-summary.csv', traffic);
fs.writeFileSync(path.join(output, 'counters.json'), JSON.stringify({ samples, summaries, traffic }, null, 2) + '\n');
for (const s of summaries.filter(s => s.kernel === 'main')) {
    const keys = ['nsys_us','ncu_us','dram_read_mib','dram_write_mib','dram_rw_gbs','dram_peak_pct','l2_read_mib','l2_read_hit_pct','active_warps_pct','sm_throughput_pct','dram_read_vs_visible_kv'];
    console.log(s.prefix, Object.fromEntries(keys.map(k => [k, +s[k + '_median'].toFixed(2)])));
}
