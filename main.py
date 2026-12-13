"""
Wash N Go Laundry - Laundry Operations and Management System (LOMS)
Core object-oriented models with CRUD operations.
Patterns used: Repository, Strategy (pricing), Observer (low-stock alerts),
State-style transition rules (order status).
"""
from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Generic, List, Optional, TypeVar


# ----------------------------------------------------------------------
# ENUMS AND RULES
# ----------------------------------------------------------------------
class OrderStatus(Enum):
    RECEIVED = "Received"
    WASHING = "Washing"
    DRYING = "Drying"
    READY = "Ready for Pickup"
    DELIVERED = "Delivered"


# Allowed status transitions (business rule: status only moves forward)
ALLOWED_TRANSITIONS = {
    OrderStatus.RECEIVED: [OrderStatus.WASHING],
    OrderStatus.WASHING: [OrderStatus.DRYING],
    OrderStatus.DRYING: [OrderStatus.READY],
    OrderStatus.READY: [OrderStatus.DELIVERED],
    OrderStatus.DELIVERED: [],
}


# ----------------------------------------------------------------------
# DOMAIN MODELS
# ----------------------------------------------------------------------
@dataclass
class Customer:
    name: str
    phone: str
    address: str = ""
    id: int = 0


@dataclass
class Employee:
    name: str
    phone: str
    position: str = "Attendant"
    active: bool = True
    id: int = 0


@dataclass
class OrderItem:
    description: str
    quantity: int
    unit_price: float

    @property
    def subtotal(self) -> float:
        return round(self.quantity * self.unit_price, 2)


@dataclass
class Payment:
    order_id: int
    amount: float
    method: str
    paid_at: datetime = field(default_factory=datetime.now)
    id: int = 0


@dataclass
class LaundryOrder:
    customer_id: int
    items: List[OrderItem]
    total: float = 0.0
    status: OrderStatus = OrderStatus.RECEIVED
    assigned_to: Optional[int] = None
    payments: List[Payment] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    id: int = 0

    @property
    def amount_paid(self) -> float:
        return round(sum(p.amount for p in self.payments), 2)

    @property
    def balance(self) -> float:
        return round(self.total - self.amount_paid, 2)


@dataclass
class InventoryItem:
    name: str
    quantity: int
    reorder_level: int
    unit: str = "units"
    id: int = 0

    @property
    def is_low(self) -> bool:
        return self.quantity <= self.reorder_level


# ----------------------------------------------------------------------
# REPOSITORY PATTERN: generic CRUD
# ----------------------------------------------------------------------
T = TypeVar("T")


class Repository(ABC, Generic[T]):
    @abstractmethod
    def create(self, entity: T) -> T: ...

    @abstractmethod
    def get(self, entity_id: int) -> Optional[T]: ...

    @abstractmethod
    def list_all(self) -> List[T]: ...

    @abstractmethod
    def update(self, entity: T) -> T: ...

    @abstractmethod
    def delete(self, entity_id: int) -> bool: ...


class InMemoryRepository(Repository[T]):
    """Stores entities in a dict. Can be swapped for a database repository."""

    def __init__(self) -> None:
        self._store: Dict[int, T] = {}
        self._seq = itertools.count(1)

    def create(self, entity: T) -> T:
        entity.id = next(self._seq)
        self._store[entity.id] = entity
        return entity

    def get(self, entity_id: int) -> Optional[T]:
        return self._store.get(entity_id)

    def list_all(self) -> List[T]:
        return list(self._store.values())

    def update(self, entity: T) -> T:
        if entity.id not in self._store:
            raise KeyError(f"Record {entity.id} not found")
        self._store[entity.id] = entity
        return entity

    def delete(self, entity_id: int) -> bool:
        return self._store.pop(entity_id, None) is not None


# ----------------------------------------------------------------------
# STRATEGY PATTERN: pricing
# ----------------------------------------------------------------------
class PricingStrategy(ABC):
    @abstractmethod
    def calculate(self, base_amount: float) -> float: ...


class StandardPricing(PricingStrategy):
    def calculate(self, base_amount: float) -> float:
        return round(base_amount, 2)


class ExpressPricing(PricingStrategy):
    """Express service costs 50% extra."""

    def calculate(self, base_amount: float) -> float:
        return round(base_amount * 1.5, 2)


# ----------------------------------------------------------------------
# OBSERVER PATTERN: low-stock alerts
# ----------------------------------------------------------------------
class StockObserver(ABC):
    @abstractmethod
    def update(self, item: InventoryItem) -> None: ...


class AdminAlert(StockObserver):
    def __init__(self) -> None:
        self.alerts: List[str] = []

    def update(self, item: InventoryItem) -> None:
        msg = (f"LOW STOCK: {item.name} has {item.quantity} {item.unit} left "
               f"(reorder level {item.reorder_level})")
        self.alerts.append(msg)
        print(f"  [ALERT] {msg}")


# ----------------------------------------------------------------------
# SERVICES (business logic layer)
# ----------------------------------------------------------------------
class CustomerService:
    def __init__(self, repo: Repository[Customer]) -> None:
        self.repo = repo

    def register(self, name: str, phone: str, address: str = "") -> Customer:
        if not name.strip() or not phone.strip():
            raise ValueError("Name and phone are required")
        return self.repo.create(Customer(name.strip(), phone.strip(), address))

    def get(self, customer_id: int) -> Optional[Customer]:
        return self.repo.get(customer_id)

    def search(self, query: str) -> List[Customer]:
        q = query.lower()
        return [c for c in self.repo.list_all() if q in c.name.lower() or q in c.phone]

    def update(self, customer: Customer) -> Customer:
        return self.repo.update(customer)

    def remove(self, customer_id: int) -> bool:
        return self.repo.delete(customer_id)


class EmployeeService:
    def __init__(self, repo: Repository[Employee]) -> None:
        self.repo = repo

    def add(self, name: str, phone: str, position: str = "Attendant") -> Employee:
        return self.repo.create(Employee(name, phone, position))

    def deactivate(self, employee_id: int) -> Employee:
        emp = self.repo.get(employee_id)
        if emp is None:
            raise KeyError("Employee not found")
        emp.active = False
        return self.repo.update(emp)


class OrderService:
    def __init__(
        self,
        orders: Repository[LaundryOrder],
        customers: Repository[Customer],
        employees: Repository[Employee],
        pricing: PricingStrategy = StandardPricing(),
    ) -> None:
        self.orders = orders
        self.customers = customers
        self.employees = employees
        self.pricing = pricing

    def create_order(
        self,
        customer_id: int,
        items: List[OrderItem],
        pricing: Optional[PricingStrategy] = None,
    ) -> LaundryOrder:
        if self.customers.get(customer_id) is None:
            raise ValueError("Customer does not exist")
        if not items:
            raise ValueError("An order must contain at least one item")
        base = sum(i.subtotal for i in items)
        total = (pricing or self.pricing).calculate(base)
        return self.orders.create(LaundryOrder(customer_id, items, total=total))

    def get_order(self, order_id: int) -> Optional[LaundryOrder]:
        return self.orders.get(order_id)

    def assign(self, order_id: int, employee_id: int) -> LaundryOrder:
        order = self._require(order_id)
        emp = self.employees.get(employee_id)
        if emp is None or not emp.active:
            raise ValueError("Employee not found or inactive")
        order.assigned_to = employee_id
        return self.orders.update(order)

    def change_status(self, order_id: int, new_status: OrderStatus) -> LaundryOrder:
        order = self._require(order_id)
        if new_status not in ALLOWED_TRANSITIONS[order.status]:
            raise ValueError(f"Invalid change: {order.status.value} -> {new_status.value}")
        order.status = new_status
        return self.orders.update(order)

    def delete_order(self, order_id: int) -> bool:
        return self.orders.delete(order_id)

    def _require(self, order_id: int) -> LaundryOrder:
        order = self.orders.get(order_id)
        if order is None:
            raise KeyError(f"Order {order_id} not found")
        return order


class PaymentService:
    def __init__(self, orders: Repository[LaundryOrder], payments: Repository[Payment]) -> None:
        self.orders = orders
        self.payments = payments

    def record_payment(self, order_id: int, amount: float, method: str) -> str:
        order = self.orders.get(order_id)
        if order is None:
            raise KeyError("Order not found")
        if amount <= 0:
            raise ValueError("Payment must be greater than zero")
        if amount > order.balance:
            raise ValueError(f"Payment exceeds outstanding balance of {order.balance:.2f}")
        payment = self.payments.create(Payment(order_id, round(amount, 2), method))
        order.payments.append(payment)
        self.orders.update(order)
        return self.generate_receipt(order, payment)

    @staticmethod
    def generate_receipt(order: LaundryOrder, payment: Payment) -> str:
        lines = [
            "=" * 38,
            "        WASH N GO LAUNDRY - RECEIPT",
            "=" * 38,
            f"Receipt No : {payment.id}",
            f"Order ID   : {order.id}",
            f"Date       : {payment.paid_at:%Y-%m-%d %H:%M}",
            f"Method     : {payment.method}",
            "-" * 38,
            f"Order Total: {order.total:10.2f}",
            f"Amount Paid: {payment.amount:10.2f}",
            f"Balance    : {order.balance:10.2f}",
            "=" * 38,
        ]
        return "\n".join(lines)


class InventoryService:
    def __init__(self, repo: Repository[InventoryItem]) -> None:
        self.repo = repo
        self._observers: List[StockObserver] = []

    def subscribe(self, observer: StockObserver) -> None:
        self._observers.append(observer)

    def _notify(self, item: InventoryItem) -> None:
        for obs in self._observers:
            obs.update(item)

    def add_item(self, name: str, quantity: int, reorder_level: int, unit: str = "units") -> InventoryItem:
        item = self.repo.create(InventoryItem(name, quantity, reorder_level, unit))
        if item.is_low:
            self._notify(item)
        return item

    def update_stock(self, item_id: int, new_quantity: int) -> InventoryItem:
        if new_quantity < 0:
            raise ValueError("Quantity cannot be negative")
        item = self.repo.get(item_id)
        if item is None:
            raise KeyError("Inventory item not found")
        item.quantity = new_quantity
        self.repo.update(item)
        if item.is_low:
            self._notify(item)
        return item

    def low_stock_items(self) -> List[InventoryItem]:
        return [i for i in self.repo.list_all() if i.is_low]

    def remove_item(self, item_id: int) -> bool:
        return self.repo.delete(item_id)


# ----------------------------------------------------------------------
# DEMONSTRATION
# ----------------------------------------------------------------------
def main() -> None:
    customer_repo = InMemoryRepository[Customer]()
    employee_repo = InMemoryRepository[Employee]()
    order_repo = InMemoryRepository[LaundryOrder]()
    payment_repo = InMemoryRepository[Payment]()
    inventory_repo = InMemoryRepository[InventoryItem]()

    customers = CustomerService(customer_repo)
    employees = EmployeeService(employee_repo)
    orders = OrderService(order_repo, customer_repo, employee_repo)
    payments = PaymentService(order_repo, payment_repo)
    inventory = InventoryService(inventory_repo)
    inventory.subscribe(AdminAlert())

    print("\n--- CREATE: customer and employee ---")
    cust = customers.register("Kofi Mensah", "0244000111", "East Legon, Accra")
    emp = employees.add("Ama Boateng", "0200111222", "Washer")
    print(cust)
    print(emp)

    print("\n--- CREATE: order ---")
    order = orders.create_order(
        cust.id,
        [OrderItem("Shirts", 5, 10.0), OrderItem("Trousers", 3, 15.0)],
    )
    print(f"Order #{order.id} total = {order.total:.2f}, status = {order.status.value}")

    print("\n--- UPDATE: assign and change status ---")
    orders.assign(order.id, emp.id)
    orders.change_status(order.id, OrderStatus.WASHING)
    print(f"Order #{order.id} assigned to employee {order.assigned_to}, status = {order.status.value}")
    try:
        orders.change_status(order.id, OrderStatus.DELIVERED)   # invalid jump
    except ValueError as err:
        print("Blocked invalid status change ->", err)

    print("\n--- PAYMENTS ---")
    print(payments.record_payment(order.id, 50.0, "Cash"))
    try:
        payments.record_payment(order.id, 500.0, "Cash")        # overpayment
    except ValueError as err:
        print("Blocked overpayment ->", err)
    print(payments.record_payment(order.id, order.balance, "Mobile Money"))

    print("\n--- STRATEGY: express pricing ---")
    express = orders.create_order(cust.id, [OrderItem("Duvet", 1, 40.0)], pricing=ExpressPricing())
    print(f"Express order #{express.id} total = {express.total:.2f}")

    print("\n--- INVENTORY + OBSERVER ---")
    detergent = inventory.add_item("Detergent", 20, 5, "kg")
    softener = inventory.add_item("Fabric Softener", 12, 4, "litres")
    inventory.update_stock(detergent.id, 4)    # triggers a low-stock alert
    print("Low-stock items:", [i.name for i in inventory.low_stock_items()])

    print("\n--- READ: search customers ---")
    print(customers.search("kofi"))

    print("\n--- UPDATE: customer record ---")
    cust.address = "Osu, Accra"
    print(customers.update(cust))

    print("\n--- DELETE ---")
    print("Delete softener:", inventory.remove_item(softener.id))
    print("Delete express order:", orders.delete_order(express.id))
    print("Remaining orders:", [o.id for o in order_repo.list_all()])


if __name__ == "__main__":
    main()
