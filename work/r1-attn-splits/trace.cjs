const assert = require('node:assert/strict');
const {DatabaseSync} = require('node:sqlite');

function traceSteps(file, split) {
    const db = new DatabaseSync(file, {readOnly: true});
    let kernels;
    try {
        kernels = db.prepare(`select k.start, k.end, k.streamId as stream, k.gridX as gx,
            k.gridY as gy, k.gridZ as gz, k.blockX as bx, k.blockY as by, k.blockZ as bz,
            s.value as name from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id
            where k.deviceId=0 order by k.start`).all();
    } finally {
        db.close();
    }
    const steps = [];
    let main = 0, combine = 0, total = 0, mainCount = 0, combineCount = 0, count = 0;
    const streams = new Set();
    for (const k of kernels) {
        const ns = k.end - k.start;
        total += ns;
        count++;
        streams.add(k.stream);
        if (k.name.includes('flash_attn_ext_vec<')) {
            assert.equal(mainCount, combineCount);
            assert.deepEqual([k.gx,k.gy,k.gz,k.bx,k.by,k.bz], [1,split,32,32,4,1]);
            assert.ok(k.name.includes('(int)128, (int)1, (ggml_type)1, (ggml_type)1, (bool)0>'));
            main += ns;
            mainCount++;
        } else if (k.name.includes('flash_attn_combine_results<')) {
            assert.equal(mainCount, combineCount + 1);
            assert.deepEqual([k.gx,k.gy,k.gz,k.bx,k.by,k.bz], [1,32,1,128,1,1]);
            combine += ns;
            combineCount++;
        } else if (k.name.includes('flash_attn')) {
            throw Error('Unexpected Attention kernel ' + k.name);
        }
        if (k.gx === 151936 && k.name.includes('mul_mat_vec_q<')) {
            assert.equal(mainCount, 36);
            assert.equal(combineCount, 36);
            steps.push({step: steps.length + 1, main_ms: main / 1e6, combine_ms: combine / 1e6,
                attention_ms: (main + combine) / 1e6, all_gpu_ms: total / 1e6,
                other_gpu_ms: (total - main - combine) / 1e6, main_count: mainCount,
                combine_count: combineCount, all_kernels: count, grid_y: split});
            main = combine = total = mainCount = combineCount = count = 0;
        }
    }
    assert.equal(steps.length, 64);
    assert.equal(count, 0);
    assert.equal(streams.size, 1);
    return steps;
}
module.exports = {traceSteps};
