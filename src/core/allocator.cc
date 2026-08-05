#include "core/allocator.h"
#include <utility>

namespace infini
{
    Allocator::Allocator(Runtime runtime) : runtime(runtime)
    {
        used = 0;
        peak = 0;
        ptr = nullptr;

        // 'alignment' defaults to sizeof(uint64_t), because it is the length of
        // the longest data type currently supported by the DataType field of
        // the tensor
        alignment = sizeof(uint64_t);
    }

    Allocator::~Allocator()
    {
        if (this->ptr != nullptr)
        {
            runtime->dealloc(this->ptr);
        }
    }

    /**
     * we need keep the used/peak correct
     * get the best match block
     * this only calculate how many bytes do we need, not real alloc memory
     */
    size_t Allocator::alloc(size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        // pad the size to the multiple of alignment
        size = this->getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来分配内存，返回起始地址偏移量
        // =================================== 作业 ===================================

        size_t addr = 0;
        // get best match block
        auto it = free_block.begin();
        auto best_match_block = free_block.end();
        for (; it != free_block.end(); it ++)
        {
            if (it->second >= size && (best_match_block == free_block.end() || it->second < best_match_block->second)) {
                best_match_block = it;
            }  
        }
        if (best_match_block != free_block.end()) 
        {
            // got the best match block
            auto block_addr = best_match_block->first;
            auto block_size = best_match_block->second;
            free_block.erase(best_match_block);
            if (block_size > size)
            {
                free_block.insert({block_addr + size, block_size - size});
            }
            addr = block_addr;
        } else if(!free_block.empty() && free_block.rbegin()->first + free_block.rbegin()->second ==  peak) 
        {
            // no match block but we can use the last block
            auto tail = std::prev(free_block.end());
            auto block_addr = tail->first;
            auto block_size = tail->second;
            free_block.erase(tail);
            peak += size - block_size;
            addr = block_addr;
        } else {
            // alloc new memory
            addr = peak;
            peak += size;
        }
        used += size;
        
        return addr;
    }

    void Allocator::free(size_t addr, size_t size)
    {
        IT_ASSERT(this->ptr == nullptr);
        size = getAlignedSize(size);

        // =================================== 作业 ===================================
        // TODO: 设计一个算法来回收内存
        // =================================== 作业 ===================================

        used -= size;

        auto block = free_block.insert({addr, size}).first;

        auto next = std::next(block);
        if (next != free_block.end() && block->first + block->second == next->first)
        {
            block->second += next->second;
            free_block.erase(next);
        }

        if (block != free_block.begin())
        {
            auto prev = std::prev(block);
            if (prev->first + prev->second == block->first)
            {
                prev->second += block->second;
                free_block.erase(block);
            }
            
        }
    }

    void *Allocator::getPtr()
    {
        if (this->ptr == nullptr)
        {
            this->ptr = runtime->alloc(this->peak);
            printf("Allocator really alloc: %p %lu bytes\n", this->ptr, peak);
        }
        return this->ptr;
    }

    size_t Allocator::getAlignedSize(size_t size)
    {
        return ((size - 1) / this->alignment + 1) * this->alignment;
    }

    void Allocator::info()
    {
        std::cout << "Used memory: " << this->used
                  << ", peak memory: " << this->peak << std::endl;
    }
}
