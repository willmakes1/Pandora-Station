// CPU-only checks of the native startup plan. No GPU, model or settings used.
#include "../../tools/dory_strata/native/memory.hpp"
#include <iostream>
#include <stdexcept>

static void expect(bool value,const char *why) { if(!value) throw std::runtime_error(why); }
int main() {
    using namespace dory::memory;
    try {
        for(auto cc:{75,80,86,89,90,100,103,107,110,120,121,130})
            expect(supported(cc/10,cc%10,32,1024,49152),"compatible baseline rejected");
        expect(!supported(7,4,32,1024,49152),"older ISA accepted");
        expect(!supported(8,6,16,1024,49152),"wrong warp size accepted");
        expect(!supported(8,6,32,256,49152),"short thread block accepted");
        expect(!supported(8,6,32,512,40319),"insufficient shared memory accepted");
        expect(supported(8,6,32,512,40320),"exact shared-memory boundary rejected");
        for(auto cc:{80,86,87,89,90,100,103,110,120,121})
            expect(int8_tensor_cores(cc/10,cc%10),"known INT8 path unavailable");
        for(auto cc:{75,79,107,130})
            expect(!int8_tensor_cores(cc/10,cc%10),"unproven INT8 path selected");
        expect(embedding_bytes==408*mib,"optional embedding layout drift");
        const auto embedding_fit=optional_reserve_bytes+embedding_bytes+64;
        expect(!fits_optional_embedding(embedding_fit-1,64),"optional lookup consumed reserved headroom");
        expect(fits_optional_embedding(embedding_fit,64),"exact optional lookup boundary rejected");
        int cases=0;
        for(int loops=1;loops<=4;++loops) for(int depth:{0,1,2,3,4,8,16})
        for(int capacity:{1,16384,98304,262144}) {
            const int drafts=loops>1?depth:0;
            auto front=path(Part::shared,loops,capacity,drafts);
            auto target=path(Part::target,loops,capacity,drafts);
            auto draft=path(Part::draft,loops,capacity,drafts);
            expect(front.caches==2 && target.caches==3*loops+1,"attention layer count");
            expect(front.state==6u*921600 && target.state==std::size_t(11*loops+6)*921600,"recurrent layer count");
            expect(front.history==drafts*front.state && target.history==drafts*target.state,"target rollback bytes");
            expect(!drafts?draft.total()==0:((draft.caches==4)&&(draft.history==(drafts-1)*draft.state)),"draft rollback bytes");
            const auto state_sum=front.total()+target.total()+draft.total();
            const auto buffers=std::size_t(512)*3264+4+96u*1024*1024+std::size_t(512)*65536*4;
            const auto tape=drafts?std::size_t(drafts+2)*3072*4:0;
            expect(runtime(loops,capacity,depth)==state_sum+buffers+tape,"runtime total drift");
            expect(required_after_upload(loops,capacity,depth)>=runtime(loops,capacity,depth),"peak below resident memory");
            if(capacity<262144) {
                const auto expected=std::size_t(3+3*loops+(drafts?4:0))*2176;
                expect(runtime(loops,capacity+1,depth)-runtime(loops,capacity,depth)==expected,"context scaling");
            }
            ++cases;
        }
        for(int bad:{0,5}) {
            bool rejected=false;
            try {runtime(bad,98304,3);} catch(const std::invalid_argument&) {rejected=true;}
            expect(rejected,"invalid loops accepted");
        }
        bool rejected=false;
        try {runtime(4,262145,3);} catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"invalid capacity accepted");
        rejected=false;
        try {runtime(4,98304,17);} catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"invalid draft count accepted");
        for(int width:{16,32,64}) {
            const auto front=path(Part::shared,4,98304,3);
            const auto draft=path(Part::draft,4,98304,3,width);
            const auto extra=front.state+draft.state+
                std::size_t(width)*(vocabulary*sizeof(float)+sizeof(int));
            expect(draft.history==2*draft.state,"parallel draft should retain only fixed rollback storage");
            expect(runtime(4,98304,3,width)-runtime(4,98304,3)==extra,"parallel allocation drift");
            expect(extra<53*mib,"parallel proposal duplicated per-token recurrent state");
        }
        for(int loops=1;loops<=4;++loops) for(int drafts=1;drafts<=4;++drafts)
        for(int capacity:{1,98304,262144}) {
            const auto front=path(Part::shared,loops,capacity,drafts,0,true);
            const auto target=path(Part::target,loops,capacity,drafts,0,true);
            const auto draft=path(Part::draft,loops,capacity,drafts,0,true);
            expect(draft.total()==0,"lookup allocated a draft path");
            expect(front.caches==2 && target.caches==3*loops+1,"lookup target depth changed");
            expect(front.history==drafts*front.state && target.history==drafts*target.state,
                   "lookup rollback history missing at selected target depth");
            expect(target.logits==std::size_t(drafts+1)*vocabulary*sizeof(float),
                   "lookup verification logits missing");
            const auto buffers=std::size_t(batch)*row_bytes+sizeof(int)+scratch_bytes+arena_bytes;
            const auto bytes=runtime(loops,capacity,drafts,0,true);
            expect(bytes==buffers+front.total()+target.total(),"lookup allocated draft tape or state");
            expect(required_after_upload(loops,capacity,drafts,0,true)>=bytes,"lookup peak below runtime");
            if(loops>1) {
                const auto removed=path(Part::draft,loops,capacity,drafts).total()+
                    std::size_t(drafts+2)*width*sizeof(float);
                expect(runtime(loops,capacity,drafts)-bytes==removed,"lookup retained draft allocation");
            }
            if(capacity<262144)
                expect(runtime(loops,capacity+1,drafts,0,true)-bytes==std::size_t(3+3*loops)*kv_row_bytes,
                       "lookup allocated draft KV cache");
            ++cases;
        }
        for(int drafts:{0,5,16}) {
            rejected=false;
            try {runtime(1,98304,drafts,0,true);} catch(const std::invalid_argument&) {rejected=true;}
            expect(rejected,"unsupported lookup count accepted");
        }
        rejected=false;
        try {runtime(4,98304,3,16,true);} catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"lookup allocated a parallel draft path");
        rejected=false;
        try {runtime(4,98304,3,65);} catch(const std::invalid_argument&) {rejected=true;}
        expect(rejected,"oversized parallel window accepted");
        // Shared Q4 branch tails do not duplicate full-context KV storage.
        for(int loops:{1,2,4}) for(int capacity:{98304,128000})
        for(int lanes:{2,3,4}) for(int ahead:{1,4,8,16,24,32,48,64,96,128}) {
            const auto bytes=lane_runtime(loops,capacity,lanes,ahead);
            expect(bytes>runtime(loops,capacity,0),"Q4 branch buffers absent");
            const auto growth=lane_runtime(loops,capacity+1,lanes,ahead)-bytes;
            expect(growth==std::size_t(3+3*loops)*kv_row_bytes,"Q4 lanes duplicate full prefix caches");
            const auto scratch_extra=lane_scratch_bytes(ahead)-scratch_bytes;
            const auto one=lane_runtime(loops,capacity,2,ahead)-runtime(loops,capacity,0)-scratch_extra;
            const auto three=lane_runtime(loops,capacity,3,ahead)-runtime(loops,capacity,0)-scratch_extra;
            expect(3*one==2*three,"Q4 private branch storage is not lane-linear");
            const auto baseline=runtime(loops,capacity,0)+scratch_extra;
            std::size_t expected=baseline;
            for(Part part:{Part::shared,Part::target}) {
                const auto p=path(part,loops,capacity,0);
                expected+=std::size_t(lanes)*(ahead+1)*(p.state+p.caches*kv_row_bytes);
            }
            expected+=std::size_t(lanes)*(ahead+1)*(vocabulary*sizeof(float)+sizeof(int));
            expected+=std::size_t(lanes)*(ahead+1)*((12288+width+14720)*sizeof(float)+2*sizeof(int));
            expect(bytes==expected,"Q4 exact allocation estimate drift");
            ++cases;
        }
        expect(lane_scratch_bytes(16)==scratch_bytes,"working sixteen-token scratch changed");
        expect(lane_scratch_bytes(64)==105431040,"wide64 attention scratch underallocated");
        expect(lane_scratch_bytes(128)==209240064,"wide128 attention scratch underallocated");
        expect(lane_rows_fit(4,127) && !lane_rows_fit(4,128),"native staging boundary drift");
        expect(lane_rows_fit(2,128) && lane_rows_fit(3,128),"valid wide staging rejected");
        for(int loops:{1,2,4}) for(int capacity:{98304,128000}) for(int lanes:{2,3,4}) {
            const auto minimum=lane_runtime(loops,capacity,lanes,16);
            expect(fit_lane_lookahead(loops,capacity,lanes,128,minimum)==16,
                   "wide request lost fitting baseline when reserve unavailable");
            expect(fit_lane_lookahead(loops,capacity,lanes,128,minimum-1)==0,
                   "wide fit altered mandatory target configuration to avoid OOM");
            expect(fit_lane_lookahead(loops,capacity,lanes,16,minimum)==16,
                   "baseline request required new reserve");
            expect(fit_lane_lookahead(loops,capacity,lanes,16,minimum-1)==0,
                   "baseline mandatory memory boundary ignored");
            for(int selected:{24,32,48,64,96}) {
                const auto available=lane_runtime(loops,capacity,lanes,selected)+lane_reserve_bytes;
                expect(fit_lane_lookahead(loops,capacity,lanes,128,available)==selected,
                       "fit ignored exact runtime plus reserve boundary");
                expect(fit_lane_lookahead(loops,capacity,lanes,128,available-1)<selected,
                       "fit consumed startup reserve");
            }
            const auto ample=lane_runtime(loops,capacity,lanes,128)+lane_reserve_bytes;
            expect(fit_lane_lookahead(loops,capacity,lanes,128,ample)==(lanes==4?96:128),
                   "fit ignored staging or user lookahead ceiling");
            for(int requested:{17,25,63,97,127}) {
                const auto exact=lane_runtime(loops,capacity,lanes,requested)+lane_reserve_bytes;
                expect(fit_lane_lookahead(loops,capacity,lanes,requested,exact)==requested,
                       "fitting requested non-step lookahead was rounded unnecessarily");
            }
            expect(fit_lane_lookahead(loops,capacity,lanes,128,runtime(loops,capacity,0)-1)==0,
                   "fit tried to shrink selected loops or context");
            ++cases;
        }
        for(int lanes:{0,1,5}) {
            rejected=false;
            try {lane_runtime(4,128000,lanes,4);} catch(const std::invalid_argument&) {rejected=true;}
            expect(rejected,"invalid Q4 lane count accepted");
        }
        for(int ahead:{0,129}) {
            rejected=false;
            try {lane_runtime(4,128000,4,ahead);} catch(const std::invalid_argument&) {rejected=true;}
            expect(rejected,"invalid Q4 lookahead accepted");
        }
        std::cout<<"Memory plans passed "<<cases<<" configurations; 4-loop/98304/3-draft mandatory runtime "
                 <<runtime(4,98304,3)<<" bytes after weights.\n";
        return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
