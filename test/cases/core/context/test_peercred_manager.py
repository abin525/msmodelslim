#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import os
import sys
import unittest
import multiprocessing
import tempfile
import socket
import struct
import time
import threading
import signal
import pickle
import random
import gc
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from multiprocessing import AuthenticationError

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from msmodelslim.core.context.peercred_manager import (
    PeercredManager, PeercredProxy, PeercredConnection,
    PeercredServer, PeercredListener, get_peer_credentials,
    MAX_MESSAGE_SIZE, SIZE_HEADER_BYTES
)


# ============================================================================
# 测试工作函数 (必须在模块顶层定义以支持spawn)
# ============================================================================

class StressTestWorkers:
    """压力测试工作函数"""
    
    @staticmethod
    def rapid_fire_operations(address, dict_id, worker_id, iterations):
        """快速连续操作，测试竞态条件"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        results = []
        for i in range(iterations):
            key = f"key_{worker_id}_{i}"
            try:
                proxy[key] = f"value_{i}"
                val = proxy.get(key)
                if val != f"value_{i}":
                    results.append(("read_mismatch", worker_id, i))
                if i % 10 == 0:
                    proxy.pop(key, None)
            except Exception as e:
                results.append(("exception", worker_id, i, str(e)))
        return results

    @staticmethod
    def contested_key_writes(address, dict_id, worker_id, iterations):
        """多个进程写入同一个key，测试数据一致性"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        for i in range(iterations):
            proxy['contested_key'] = f"worker{worker_id}_iter{i}"
        return proxy.get('contested_key')

    @staticmethod
    def cascade_delete(address, dict_ids, worker_id):
        """级联删除操作"""
        results = []
        for dict_id in dict_ids:
            try:
                proxy = PeercredProxy(address, dict_id, 'dict')
                for i in range(10):
                    proxy[f"key_{i}"] = f"value_{i}"
                proxy.clear()
                results.append(("success", dict_id))
            except Exception as e:
                results.append(("error", dict_id, str(e)))
        return results


class ConnectionFailureWorkers:
    """连接故障测试工作函数"""
    
    @staticmethod
    def operate_during_server_kill(address, dict_id, sync_event):
        """在服务器被杀死时进行操作"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        results = []
        
        # 等待信号开始操作
        sync_event.wait(timeout=5)
        
        for i in range(50):
            try:
                proxy[f"key_{i}"] = f"value_{i}"
                results.append(("success", i))
                time.sleep(0.01)
            except (EOFError, BrokenPipeError, ConnectionResetError) as e:
                results.append(("connection_lost", i, type(e).__name__))
                break
            except Exception as e:
                results.append(("error", i, type(e).__name__))
        return results

    @staticmethod
    def slow_consumer(address, dict_id, delay):
        """慢速消费者，测试超时处理"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        time.sleep(delay)
        try:
            proxy['slow_key'] = 'slow_value'
            return "success"
        except socket.timeout:
            return "timeout"
        except Exception as e:
            return f"error: {type(e).__name__}"

    @staticmethod
    def connection_leak_test(address, dict_id, num_connections):
        """测试连接泄露场景"""
        results = []
        for i in range(num_connections):
            try:
                # 每次创建新连接但不关闭
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(address)
                conn = PeercredConnection(sock)
                conn.send({
                    'obj_id': dict_id,
                    'obj_type': 'dict',
                    'method': '__setitem__',
                    'args': (f'key_{i}', f'value_{i}'),
                    'kwargs': {}
                })
                result = conn.recv()
                results.append(("success", i))
                # 故意不关闭连接，模拟泄露
                if i % 5 == 0:
                    conn.close()
            except Exception as e:
                results.append(("error", i, str(e)))
        return results


class DataCorruptionWorkers:
    """数据损坏/异常测试工作函数"""
    
    @staticmethod
    def send_unserializable_data(address, dict_id):
        """尝试发送不可序列化的数据"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        try:
            # 尝试发送lambda函数（不可pickle）
            proxy['bad_key'] = lambda x: x
            return "should_have_failed"
        except (TypeError, pickle.PicklingError, AttributeError):
            return "pickle_error_expected"
        except Exception as e:
            return f"unexpected_error: {type(e).__name__}"

    @staticmethod
    def circular_reference(address, dict_id):
        """测试循环引用处理"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        try:
            a = {}
            b = {'ref': a}
            a['ref'] = b
            proxy['circular'] = a
            return "success"
        except Exception as e:
            return f"error: {type(e).__name__}"

    @staticmethod
    def large_key_writes(address, dict_id, size_mb):
        """写入大key，测试消息大小限制"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        try:
            large_data = 'x' * (size_mb * 1024 * 1024)
            proxy['large_key'] = large_data
            return f"success_{size_mb}mb"
        except (ValueError, MemoryError) as e:
            return f"size_limit_hit: {type(e).__name__}"
        except Exception as e:
            return f"error: {type(e).__name__}"

    @staticmethod
    def binary_key_values(address, dict_id):
        """测试二进制数据"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        try:
            # 各种特殊二进制数据
            proxy[b'bytes_key'] = b'bytes_value'
            proxy['null_data'] = b'\x00\x01\x02\x03'
            proxy['utf8_data'] = "中文测试 🎉".encode('utf-8')
            retrieved = proxy[b'bytes_key']
            return "success" if retrieved == b'bytes_value' else "data_corrupted"
        except Exception as e:
            return f"error: {type(e).__name__}"


class ConcurrentAbuseWorkers:
    """并发滥用测试"""
    
    @staticmethod
    def dictionary_stress(address, dict_id, worker_id, operations):
        """对同一个字典进行高强度混合操作"""
        proxy = PeercredProxy(address, dict_id, 'dict')
        results = {
            'writes': 0,
            'reads': 0, 
            'deletes': 0,
            'errors': []
        }
        
        for op_idx in range(operations):
            try:
                op = random.choice(['write', 'read', 'delete', 'update', 'keys', 'items'])
                
                if op == 'write':
                    proxy[f"{worker_id}_key_{op_idx}"] = f"value_{op_idx}"
                    results['writes'] += 1
                elif op == 'read':
                    _ = proxy.get(f"{worker_id}_key_{op_idx}", None)
                    results['reads'] += 1
                elif op == 'delete':
                    if op_idx > 0:
                        proxy.pop(f"{worker_id}_key_{op_idx-1}", None)
                        results['deletes'] += 1
                elif op == 'update':
                    proxy.update({f"batch_{i}": i for i in range(5)})
                    results['writes'] += 5
                elif op == 'keys':
                    _ = proxy.keys()
                    results['reads'] += 1
                elif op == 'items':
                    _ = proxy.items()
                    results['reads'] += 1
                    
            except Exception as e:
                results['errors'].append((op_idx, type(e).__name__))
                
        return results

    @staticmethod
    def nested_operations(address, dict_ids, worker_id, depth):
        """嵌套操作 - 跨多个字典操作"""
        results = []
        for i in range(depth):
            try:
                dict_id = random.choice(dict_ids)
                proxy = PeercredProxy(address, dict_id, 'dict')
                
                # 写入并立即读取
                key = f"nested_{worker_id}_{i}"
                proxy[key] = {"depth": i, "worker": worker_id}
                val = proxy[key]
                
                if val.get("depth") != i:
                    results.append(("data_mismatch", i))
                else:
                    results.append(("success", i))
                    
            except Exception as e:
                results.append(("error", i, str(e)))
                
        return results


class LifecycleWorkers:
    """生命周期测试工作函数"""
    
    @staticmethod
    def no_op_worker(address, dict_id):
        """空操作工作进程，用于测试孤儿进程"""
        pass


class ProductionWorkers:
    """生产环境模拟工作函数"""
    
    @staticmethod
    def production_simulator(args):
        """模拟生产环境的工作进程"""
        worker_id, iterations, address, user_cache_id, session_store_id, config_id = args
        
        results = {'writes': 0, 'reads': 0, 'errors': []}
        
        user_cache = PeercredProxy(address, user_cache_id, 'dict')
        session_store = PeercredProxy(address, session_store_id, 'dict')
        config = PeercredProxy(address, config_id, 'dict')
        
        for i in range(iterations):
            try:
                user_cache[f'user_{worker_id}_{i}'] = {
                    'id': worker_id * 1000 + i,
                    'data': 'x' * (i % 1000)
                }
                results['writes'] += 1
                
                _ = config.get('max_users')
                results['reads'] += 1
                
                if i % 10 == 0:
                    session_store[f'session_{worker_id}'] = {
                        'last_active': i,
                        'data': list(range(i % 10))
                    }
                    results['writes'] += 1
                    
            except Exception as e:
                results['errors'].append(str(e))
                
        return results


# ============================================================================
# 异常场景测试类
# ============================================================================

class TestNetworkFailureScenarios(unittest.TestCase):
    """网络故障场景测试"""

    def test_server_crash_during_operations(self):
        """测试服务器在操作期间崩溃的场景"""
        socket_path = tempfile.mktemp(suffix='.sock')
        
        # 启动服务器进程
        manager = PeercredManager(address=socket_path)
        manager.start()
        
        # 创建共享字典
        d = manager.dict({'initial': 'data'})
        
        # 使用Manager写入一些数据
        d['key1'] = 'value1'
        
        # 强制终止服务器进程
        if manager._process and manager._process.is_alive():
            manager._process.kill()
            manager._process.join(timeout=2)
        
        # 尝试在服务器死后操作
        with self.assertRaises((BrokenPipeError, ConnectionResetError, EOFError,
                                ConnectionRefusedError)):
            d['key2'] = 'value2'

    def test_half_open_connection(self):
        """测试半开连接场景"""
        with PeercredManager() as manager:
            # 创建多个连接但只使用一部分
            connections = []
            for i in range(5):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(manager.address)
                conn = PeercredConnection(sock)
                connections.append(conn)
            
            # 只通过第一个连接发送数据
            connections[0].send({
                'action': 'create',
                'obj_id': 'test_dict',
                'obj_type': 'dict',
                'args': (),
                'kwargs': {}
            })
            response = connections[0].recv()
            self.assertIsNone(response)
            
            # 其他连接保持打开但不通信（半开状态）
            time.sleep(0.5)
            
            # 清理所有连接
            for conn in connections:
                conn.close()

    def test_connection_timeout(self):
        """测试连接超时处理"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            # 创建大量慢速操作
            processes = []
            for i in range(10):
                p = multiprocessing.Process(
                    target=ConnectionFailureWorkers.slow_consumer,
                    args=(manager.address, d.obj_id, 0.1)
                )
                p.start()
                processes.append(p)
            
            # 等待所有进程完成
            for p in processes:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    self.fail("Process should have completed or timed out")

    def test_client_disconnect_mid_request(self):
        """测试客户端在请求中途断开"""
        with PeercredManager() as manager:
            # 创建字典
            d = manager.dict()
            
            # 创建一个线程在请求中途关闭socket
            def abortive_sender():
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(manager.address)
                # 只发送消息头的一部分就关闭
                sock.send(b'\x00\x00')
                sock.close()
            
            threads = [threading.Thread(target=abortive_sender) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            # 验证服务器仍然正常工作
            time.sleep(0.1)
            d['test'] = 'value'
            self.assertEqual(d['test'], 'value')


class TestConcurrentRaceConditions(unittest.TestCase):
    """并发竞态条件测试"""

    def test_contested_key_writes(self):
        """测试多个进程写入同一个key的一致性"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            num_workers = 10
            iterations = 50
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        StressTestWorkers.contested_key_writes,
                        manager.address, d.obj_id, i, iterations
                    )
                    for i in range(num_workers)
                ]
                
                results = [f.result(timeout=30) for f in as_completed(futures)]
            
            # 最终值应该是某个进程最后一次写入的值
            final_value = d.get('contested_key')
            self.assertIsNotNone(final_value)
            # 验证格式正确
            self.assertRegex(final_value, r'worker\d+_iter\d+')

    def test_rapid_fire_concurrent_operations(self):
        """快速并发操作测试"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            num_workers = 20
            iterations = 100
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        StressTestWorkers.rapid_fire_operations,
                        manager.address, d.obj_id, i, iterations
                    )
                    for i in range(num_workers)
                ]
                
                all_results = []
                for f in as_completed(futures):
                    result = f.result(timeout=30)
                    all_results.extend(result)
                
                # 检查错误
                errors = [r for r in all_results if r[0] in ('exception', 'read_mismatch')]
                self.assertEqual(len(errors), 0, f"Found errors: {errors[:10]}")

    def test_mixed_operations_storm(self):
        """混合操作风暴测试"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            num_workers = 15
            operations = 200
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        ConcurrentAbuseWorkers.dictionary_stress,
                        manager.address, d.obj_id, i, operations
                    )
                    for i in range(num_workers)
                ]
                
                total_writes = 0
                total_errors = []
                
                for f in as_completed(futures):
                    result = f.result(timeout=60)
                    total_writes += result['writes']
                    total_errors.extend(result['errors'])
                
                # 验证没有意外错误
                self.assertEqual(len(total_errors), 0, 
                               f"Unexpected errors: {total_errors[:10]}")

    def test_nested_dict_operations(self):
        """嵌套字典操作测试"""
        with PeercredManager() as manager:
            # 创建多个共享字典
            dicts = [manager.dict() for _ in range(5)]
            dict_ids = [d.obj_id for d in dicts]
            
            num_workers = 8
            depth = 50
            
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(
                        ConcurrentAbuseWorkers.nested_operations,
                        manager.address, dict_ids, i, depth
                    )
                    for i in range(num_workers)
                ]
                
                all_results = []
                for f in as_completed(futures):
                    all_results.extend(f.result(timeout=30))
                
                # 验证大多数操作成功
                successes = [r for r in all_results if r[0] == 'success']
                errors = [r for r in all_results if r[0] == 'error']
                
                # 允许少量错误（由于竞争）
                success_rate = len(successes) / len(all_results) if all_results else 0
                self.assertGreater(success_rate, 0.95, 
                                 f"Success rate too low: {success_rate}")


class TestDataSerializationFailures(unittest.TestCase):
    """数据序列化异常测试"""

    def test_unserializable_data(self):
        """测试不可序列化数据的处理"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            # 在工作进程中尝试写入不可序列化的数据
            p = multiprocessing.Process(
                target=DataCorruptionWorkers.send_unserializable_data,
                args=(manager.address, d.obj_id)
            )
            p.start()
            p.join(timeout=5)
            
            # 应该正常处理错误，不影响后续操作
            d['normal_key'] = 'normal_value'
            self.assertEqual(d['normal_key'], 'normal_value')

    def test_circular_reference(self):
        """测试循环引用处理"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            p = multiprocessing.Process(
                target=DataCorruptionWorkers.circular_reference,
                args=(manager.address, d.obj_id)
            )
            p.start()
            p.join(timeout=5)
            self.assertEqual(p.exitcode, 0)

    def test_large_data_handling(self):
        """测试大数据处理"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            # 测试正常大小数据
            with ProcessPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(
                        DataCorruptionWorkers.large_key_writes,
                        manager.address, d.obj_id, 1
                    )
                    for _ in range(3)
                ]
                
                results = [f.result(timeout=10) for f in futures]
                # 1MB应该成功
                self.assertTrue(all('success' in r for r in results))

    def test_binary_data_preservation(self):
        """测试二进制数据完整性"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            p = multiprocessing.Process(
                target=DataCorruptionWorkers.binary_key_values,
                args=(manager.address, d.obj_id)
            )
            p.start()
            p.join(timeout=5)
            self.assertEqual(p.exitcode, 0)

    def test_malformed_message_header(self):
        """测试畸形消息头处理"""
        with PeercredManager() as manager:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(manager.address)
            
            try:
                # 发送超大消息大小（可能导致内存问题）
                sock.sendall(struct.pack('!I', 0xFFFFFFFF))
                # 服务器应该拒绝或关闭连接
                time.sleep(0.1)
                
                # 验证服务器仍在运行
                d = manager.dict()
                d['test'] = 'value'
                self.assertEqual(d['test'], 'value')
            finally:
                sock.close()


class TestPermissionSecurityScenarios(unittest.TestCase):
    """权限安全场景测试"""

    def test_allowed_uids_strict_checking(self):
        """测试严格的UID权限检查"""
        socket_path = tempfile.mktemp(suffix='.sock')
        
        try:
            # 只允许特定UID（当前用户UID + 1）
            current_uid = os.getuid()
            allowed_uids = {current_uid + 1}  # 不允许当前用户
            
            listener = PeercredListener(socket_path, allowed_uids=allowed_uids)
            listener.start()
            
            # 尝试连接应该被拒绝
            client_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client_sock.settimeout(2.0)
            
            try:
                client_sock.connect(socket_path)
                # 尝试接收数据，应该会被断开
                data = client_sock.recv(1)
                # 如果能收到数据说明认证被绕过
                self.fail("Should have been rejected due to UID mismatch")
            except (socket.timeout, ConnectionResetError, BrokenPipeError):
                pass  # 预期的行为
            finally:
                client_sock.close()
                listener.close()
                
        finally:
            if os.path.exists(socket_path):
                os.unlink(socket_path)

    def test_socket_file_permissions(self):
        """测试socket文件权限"""
        with PeercredManager() as manager:
            # 检查socket文件权限
            import stat
            mode = os.stat(manager.address).st_mode
            
            # 不应该有组或其他用户的写权限
            self.assertEqual(mode & stat.S_IWGRP, 0)
            self.assertEqual(mode & stat.S_IWOTH, 0)


class TestResourceExhaustionScenarios(unittest.TestCase):
    """资源耗尽场景测试"""

    def test_many_simultaneous_connections(self):
        """测试大量并发连接"""
        with PeercredManager() as manager:
            d = manager.dict()

            num_connections = 10
            connections = []

            try:
                for i in range(num_connections):
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    sock.settimeout(5.0)
                    sock.connect(manager.address)
                    conn = PeercredConnection(sock)
                    connections.append(conn)

                    if i % 5 == 0:
                        conn.send({
                            'obj_id': d.obj_id,
                            'obj_type': 'dict',
                            'method': '__setitem__',
                            'args': (f'conn_{i}', f'val_{i}'),
                            'kwargs': {}
                        })
                        conn.recv()

                    time.sleep(0.01)

                self.assertIn('conn_0', d)
                self.assertIn('conn_5', d)

            finally:
                for conn in connections:
                    try:
                        conn.close()
                    except:
                        pass

    def test_rapid_create_destroy_cycle(self):
        """测试快速创建销毁循环"""
        with PeercredManager() as manager:
            for i in range(50):
                d = manager.dict({'iteration': i})
                d['key'] = f'value_{i}'
                self.assertEqual(d['iteration'], i)
                # dict会自动gc，测试资源回收
                del d
                
                if i % 10 == 0:
                    gc.collect()


class TestLifecycleEdgeCases(unittest.TestCase):
    """生命周期边界情况测试"""

    def test_double_close(self):
        """测试重复关闭"""
        with PeercredManager() as manager:
            d = manager.dict()
            d['key'] = 'value'
            
            # 获取底层连接并关闭两次
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(manager.address)
            conn = PeercredConnection(sock)
            conn.close()
            
            # 第二次关闭不应该报错
            try:
                conn.close()
            except:
                pass

    def test_manager_restart(self):
        """测试Manager重启后的行为"""
        socket_path = tempfile.mktemp(suffix='.sock')
        
        # 第一个Manager
        manager1 = PeercredManager(address=socket_path)
        manager1.start()
        d1 = manager1.dict({'data': 'from_first'})
        
        # 关闭第一个
        manager1.shutdown()
        time.sleep(0.5)
        
        # 第二个Manager使用同一路径
        manager2 = PeercredManager(address=socket_path)
        manager2.start()
        d2 = manager2.dict({'data': 'from_second'})
        
        self.assertEqual(d2['data'], 'from_second')
        manager2.shutdown()

    def test_proxy_after_manager_shutdown(self):
        """测试Manager关闭后proxy的行为"""
        socket_path = tempfile.mktemp(suffix='.sock')
        
        manager = PeercredManager(address=socket_path)
        manager.start()
        d = manager.dict({'key': 'value'})
        
        # 保存proxy信息
        address = manager.address
        obj_id = d.obj_id
        
        # 关闭Manager
        manager.shutdown()
        time.sleep(0.2)
        
        # 尝试使用proxy
        with self.assertRaises((ConnectionRefusedError, FileNotFoundError)):
            d['new_key'] = 'new_value'

    def test_orphaned_process_cleanup(self):
        """测试孤儿进程清理"""
        with PeercredManager() as manager:
            d = manager.dict()
            
            # 创建子进程并立即退出，不等待子进程
            p = multiprocessing.Process(
                target=LifecycleWorkers.no_op_worker,
                args=(manager.address, d.obj_id)
            )
            p.start()
            # 不join，模拟孤儿进程
            del p
            gc.collect()
            
            # 主进程继续正常工作
            time.sleep(0.2)
            d['test'] = 'value'
            self.assertEqual(d['test'], 'value')


# ============================================================================
# 集成压力测试
# ============================================================================

class TestIntegratedStress(unittest.TestCase):
    """集成压力测试 - 模拟真实场景的复杂组合"""

    def test_production_simulation(self):
        """
        模拟生产环境:
        - 多个字典共享数据
        - 高并发读写
        - 间歇性连接断开
        - 大小区间不一的数据
        """
        with PeercredManager() as manager:
            user_cache = manager.dict()
            session_store = manager.dict()
            config = manager.dict({'max_users': 1000, 'timeout': 30})

            with ProcessPoolExecutor(max_workers=10) as executor:
                worker_args = [
                    (i, 100, manager.address, user_cache.obj_id,
                     session_store.obj_id, config.obj_id)
                    for i in range(10)
                ]
                futures = [
                    executor.submit(ProductionWorkers.production_simulator, args)
                    for args in worker_args
                ]

                total_results = {'writes': 0, 'reads': 0, 'errors': []}
                for f in as_completed(futures):
                    result = f.result(timeout=60)
                    total_results['writes'] += result['writes']
                    total_results['reads'] += result['reads']
                    total_results['errors'].extend(result['errors'])

                self.assertEqual(len(total_results['errors']), 0,
                               f"Unexpected errors: {total_results['errors'][:5]}")
                self.assertGreater(total_results['writes'], 500)
                self.assertGreater(total_results['reads'], 500)

